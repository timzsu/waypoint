"""A claude_tty session switches back by itself after a safeguard switch, through
the ``/model`` selector, against captured screens."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_tty_transcripts import FedSource, jsonl
from test_claude_model_fallback import (
    make_runtime,
    picked,
    session_of,
    switched,
)
from waypoint.backends.claude_tty.auto_switch_back import AutoSwitchBack
from waypoint.backends.claude_tty.plugin import (
    ClaudeTtyPlugin,
    ClaudeTtyPluginConfig,
)
from waypoint.backends.claude_tty.tailer import TranscriptTailer
from waypoint.runtime import SessionRuntime
from waypoint.schemas import SessionStatus

FIXTURES = Path(__file__).parent / "fixtures" / "claude_tty_pane"
UP = b"\x1b[A"
COMPACTED = {"type": "system", "subtype": "compact_boundary", "compactMetadata": {}}


def _screen(name: str) -> str:
    return (FIXTURES / f"{name}.txt").read_text()


def _pane(
    monkeypatch: pytest.MonkeyPatch, runtime: SessionRuntime, *screens: str
) -> AsyncMock:
    """Show ``screens`` in turn, the last one for good; return the sent keys' mock."""
    queue = list(screens)

    async def capture(_target: str) -> str:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    sent = AsyncMock()
    monkeypatch.setattr(runtime.tmux, "capture_snapshot", capture)
    monkeypatch.setattr(runtime.tmux, "send_bytes", sent)
    return sent


def _keys(sent: AsyncMock) -> list[bytes]:
    return [call.args[1] for call in sent.call_args_list]


async def _read(runtime: SessionRuntime, *records: dict[str, Any]) -> None:
    source = FedSource()
    tailer = TranscriptTailer(
        session_id="s1", source=source, runtime=runtime, plugin=MagicMock()
    )
    source.feed(jsonl(*records))
    await tailer._drain()
    await runtime.update_session_fields("s1", status=SessionStatus.IDLE)


async def _tick(runtime: SessionRuntime) -> None:
    await AutoSwitchBack("s1", runtime, MagicMock(), poll_seconds=0).tick()


async def test_a_compaction_brings_the_chosen_model_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime(tmp_path)
    await _read(runtime, switched(), COMPACTED)
    on_fable = _screen("model_picker_session")
    on_opus = on_fable.replace("❯ 3.", "  3.").replace("  2.  Opus", "❯ 2.  Opus")
    sent = _pane(
        monkeypatch,
        runtime,
        _screen("ready"),
        on_fable,
        on_opus,
        _screen("model_switch_confirm"),
        _screen("ready"),
    )

    await _tick(runtime)
    await _read(runtime, picked("Opus 5.6"))

    assert _keys(sent) == [b"/model", b"\r", UP, b"s", b"\r"]
    session = session_of(runtime)
    assert (session.model, session.fallback_model) == ("opus", None)


async def test_a_switch_waits_before_trying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime(tmp_path)
    await _read(runtime, switched())
    sent = _pane(monkeypatch, runtime, _screen("ready"))

    await _tick(runtime)

    sent.assert_not_called()
    state = session_of(runtime).transport_state["auto_switch_back"]
    wait = datetime.fromisoformat(state["next_try_at"]) - datetime.now(UTC)
    assert timedelta(minutes=29) < wait <= timedelta(minutes=30)


async def test_a_pick_that_fails_is_noted_and_waits_longer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime(tmp_path)
    await _read(runtime, switched(), COMPACTED)
    # The selector never opens.
    sent = _pane(monkeypatch, runtime, _screen("ready"))

    await _tick(runtime)
    await _tick(runtime)

    assert _keys(sent) == [b"/model", b"\r"]
    assert session_of(runtime).transport_state["auto_switch_back"]["attempts"] == 1
    assert any(
        "Could not switch this session back to Opus 5.6" in event.text
        for event in runtime.storage.list_events("s1")
    )


@pytest.mark.parametrize(
    "enabled, model, extra",
    [
        (False, "claude-sonnet-5-5", None),
        (True, "opus", {"switchModelsOnFlag": True}),
        (
            True,
            "claude-sonnet-5-5",
            {
                "switchModelsOnFlag": True,
                "env": {
                    "ANTHROPIC_CUSTOM_MODEL_OPTION": "claude-sonnet-5-5",
                    "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": "Sonnet 5.5",
                },
            },
        ),
    ],
    ids=["off", "alias", "version"],
)
def test_the_launch_args_follow_the_setting_and_the_model(
    enabled: bool,
    model: str,
    extra: dict[str, Any] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = ClaudeTtyPlugin()
    config = ClaudeTtyPluginConfig(auto_switch_back=enabled)
    monkeypatch.setattr(plugin, "_config", lambda _runtime: config)
    launch = ["--resume", "t", "--model", model]

    args = plugin._launch_command_args(make_runtime(tmp_path), launch, "s1")

    assert args[: len(launch)] == launch
    added = args[len(launch) :]
    assert (json.loads(added[1]) if added else None) == extra
