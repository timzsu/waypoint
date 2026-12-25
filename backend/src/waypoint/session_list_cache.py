"""Each session's list JSON, kept in memory and re-encoded only once it changes."""

import json
import sqlite3
from collections.abc import Callable, Sequence
from typing import NamedTuple

from waypoint.context_watch.store import ContextWatchStore
from waypoint.schemas import ContextWatchSummary, SessionRecord

_MARK_CHANGED = "waypoint_session_changed"


class SessionListEntry(NamedTuple):
    """A session's encoded record, with the fields the list filters on."""

    id: str
    spawner_session_id: str | None
    tags: dict[str, str]
    context_watch: ContextWatchSummary | None
    encoded: str


def _encode(record: SessionRecord) -> SessionListEntry:
    # The arguments ``JSONResponse`` writes a body with.
    encoded = json.dumps(
        record.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return SessionListEntry(
        record.id,
        record.spawner_session_id,
        record.tags,
        record.context_watch,
        encoded,
    )


class SessionListCache:
    """Owned by ``Storage``, which calls ``entries`` under its lock."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        watches: ContextWatchStore,
        load: Callable[[Sequence[str]], list[SessionRecord]],
    ) -> None:
        self._connection = connection
        self._watches = watches
        self._load = load
        self._entries: dict[str, SessionListEntry] = {}
        self._changed: set[str] = set()
        self._data_version = self._read_data_version()
        # Triggers see every write on this connection, whichever code makes it.
        connection.create_function(_MARK_CHANGED, 1, self._changed.add)
        connection.executescript(f"""
            CREATE TEMP TRIGGER session_list_insert AFTER INSERT ON main.sessions
            BEGIN SELECT {_MARK_CHANGED}(NEW.id); END;
            CREATE TEMP TRIGGER session_list_update AFTER UPDATE ON main.sessions
            BEGIN SELECT {_MARK_CHANGED}(NEW.id); END;
            """)

    def entries(self) -> list[SessionListEntry]:
        """Every session, newest activity first."""
        data_version = self._read_data_version()
        if data_version != self._data_version:
            # Another process committed, and no trigger here saw what it wrote.
            self._entries.clear()
            self._data_version = data_version
        ids = [
            row[0]
            for row in self._connection.execute(
                "SELECT id FROM sessions ORDER BY last_event_at DESC, created_at DESC"
            )
        ]
        # A context watch rides on the record from outside the session's row.
        watches = self._watches.summaries
        outdated = [
            session_id
            for session_id in ids
            if session_id in self._changed
            or session_id not in self._entries
            or self._entries[session_id].context_watch != watches.get(session_id)
        ]
        for record in self._load(outdated):
            self._entries[record.id] = _encode(record)
        self._changed.clear()
        # Drops deleted sessions and takes the current order.
        self._entries = {session_id: self._entries[session_id] for session_id in ids}
        return list(self._entries.values())

    def _read_data_version(self) -> int:
        return self._connection.execute("PRAGMA data_version").fetchone()[0]
