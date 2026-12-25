"""The full session list is served from records encoded once per change."""

import json
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from waypoint.context_watch.contracts import WatchConfig, WatchRecord
from waypoint.schemas import (
    EventKind,
    EventRecord,
    SessionRecord,
    SessionSource,
    SessionStatus,
    TokenUsageInit,
    TokenUsageRecord,
)
from waypoint.storage import Storage

BASE = datetime(2026, 1, 1, tzinfo=UTC)
LATER = BASE + timedelta(hours=1)


def _record(session_id: str) -> SessionRecord:
    return SessionRecord(
        id=session_id,
        backend="codex",
        source=SessionSource.MANAGED,
        title=session_id,
        cwd="/work/proj",
        status=SessionStatus.IDLE,
        created_at=BASE,
        updated_at=BASE,
        last_event_at=BASE,
        raw_log_path="/tmp/raw.log",
        structured_log_path="/tmp/events.jsonl",
    )


def _write_from_another_process(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as other:
        other.execute("UPDATE sessions SET title = 'renamed' WHERE id = 'one'")
        other.commit()


WRITES: dict[str, Callable[[Storage], object]] = {
    "create": lambda s: s.create_session(_record("three")),
    "update": lambda s: s.update_session("one", title="renamed"),
    "read marker": lambda s: s.mark_session_read("one", LATER),
    "token usage": lambda s: s.record_token_usage(
        "one",
        TokenUsageRecord(record_id="turn", source="codex", observed_at=LATER),
        init=TokenUsageInit(coverage="entire_waypoint_session", observed_from=BASE),
    ),
    "event": lambda s: s.append_event(
        EventRecord(
            session_id="one",
            ts=LATER,
            kind=EventKind.AGENT_OUTPUT,
            text="done",
            sequence=s.next_sequence("one"),
        )
    ),
    "context watch": lambda s: s.context_watches.save(
        WatchRecord(target_id="one", config=WatchConfig(lead_id="two"))
    ),
    "delete": lambda s: s.delete_session("one"),
    "another process": _write_from_another_process,
}


def _listed(storage: Storage) -> list[object]:
    return [json.loads(entry.encoded) for entry in storage.list_session_entries()]


def _built(storage: Storage) -> list[object]:
    return [record.model_dump(mode="json") for record in storage.list_sessions()]


@pytest.mark.parametrize("write", WRITES.values(), ids=WRITES.keys())
def test_list_follows_every_write(
    tmp_path: Path, write: Callable[[Storage], object]
) -> None:
    storage = Storage(tmp_path / "waypoint.db")
    storage.create_session(_record("one"))
    storage.create_session(_record("two"))
    before = _listed(storage)

    write(storage)

    assert _listed(storage) == _built(storage)
    assert _listed(storage) != before


def test_only_changed_sessions_are_encoded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = Storage(tmp_path / "waypoint.db")
    storage.create_session(_record("one"))
    storage.create_session(_record("two"))
    storage.list_session_entries()
    loaded: list[list[str]] = []

    def load(session_ids: Sequence[str]) -> list[SessionRecord]:
        loaded.append(list(session_ids))
        return storage.get_sessions_by_ids(session_ids)

    monkeypatch.setattr(storage._session_list, "_load", load)

    storage.list_session_entries()
    storage.update_session("two", title="renamed")
    storage.list_session_entries()

    assert loaded == [[], ["two"]]
