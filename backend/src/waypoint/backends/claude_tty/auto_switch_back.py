"""Switch back by itself after Claude's safeguards switched a session's model.

It picks the chosen model in the ``/model`` selector for the session only, so
the process, with its background tasks, keeps running. The transcript records
the pick, which ends the switch as a pick by hand does.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from waypoint.backends.claude_code.model_fallback import model_label
from waypoint.backends.claude_tty import pane_dialog
from waypoint.backends.claude_tty.dialog_watch import pane_target
from waypoint.backends.tmux.adapter import TmuxError
from waypoint.backends.tmux.transport import TmuxTransport
from waypoint.schemas import SessionRecord, SessionStatus

if TYPE_CHECKING:
    from waypoint.backends.claude_tty.plugin import ClaudeTtyPlugin
    from waypoint.runtime import SessionRuntime

_STATE_KEY = "auto_switch_back"
# The wait after each switch since the last compaction; past the last one only a
# compaction, which drops the prompt cache anyway, brings another try.
_BACKOFF = (timedelta(minutes=30), timedelta(hours=1), timedelta(hours=2))
_UP, _DOWN, _ESC = b"\x1b[A", b"\x1b[B", b"\x1b"


class _State(BaseModel):
    # The chosen model the count is about.
    model: str | None
    attempts: int = 0
    next_try_at: datetime | None = None

    def counted(self, now: datetime) -> _State:
        """One more switch or failed try, with the wait it earns."""
        attempts = self.attempts + 1
        wait = _BACKOFF[attempts - 1] if attempts <= len(_BACKOFF) else None
        return _State(
            model=self.model,
            attempts=attempts,
            next_try_at=now + wait if wait else None,
        )

    def due(self, now: datetime) -> bool:
        if self.attempts > len(_BACKOFF):
            return False
        return self.next_try_at is None or now >= self.next_try_at


def picker_position(options: list[pane_dialog.DialogOption], label: str) -> int | None:
    """The row of the ``/model`` selector naming ``label``.

    A row is a name column and a description that starts with the catalogue name
    (``Fable  Fable 5.2 · …``), or the name alone; the name column wins.
    """
    wanted = label.strip().casefold()
    rows = [
        [
            part.rstrip("✔").strip().casefold()
            for part in re.split(r"\s{2,}|·", option.label)
        ]
        for option in options
    ]
    for position, parts in enumerate(rows):
        if parts[0] == wanted:
            return position
    return next((i for i, parts in enumerate(rows) if wanted in parts), None)


class AutoSwitchBack:
    """One session's automatic switch back; every call is a no-op unless the
    transport's ``auto_switch_back`` is on."""

    def __init__(
        self,
        session_id: str,
        runtime: SessionRuntime,
        plugin: ClaudeTtyPlugin,
        *,
        poll_seconds: float = 0.25,
        passes: int = 24,
    ) -> None:
        self._session_id = session_id
        self._runtime = runtime
        self._plugin = plugin
        self._poll_seconds = poll_seconds
        self._passes = passes

    def _switched_session(self) -> SessionRecord | None:
        """The session, if the feature is on and Claude runs another model."""
        if not self._plugin.auto_switch_back_enabled(self._runtime):
            return None
        session = self._runtime.storage.get_session(self._session_id)
        if session is None or session.fallback_model is None or session.model is None:
            return None
        return session

    def _state(self, session: SessionRecord) -> _State:
        try:
            state = _State.model_validate(session.transport_state.get(_STATE_KEY))
        except ValidationError:
            return _State(model=session.model)
        return state if state.model == session.model else _State(model=session.model)

    async def _save(self, state: _State) -> None:
        session = self._runtime.storage.get_session(self._session_id)
        if session is None:
            return
        await self._runtime.update_session_fields(
            self._session_id,
            transport_state={
                **session.transport_state,
                _STATE_KEY: state.model_dump(mode="json"),
            },
        )

    async def note_switch(self) -> None:
        """Start the wait after the safeguards switched the model."""
        if (session := self._switched_session()) is not None:
            await self._save(self._state(session).counted(datetime.now(UTC)))

    async def note_compaction(self) -> None:
        """A compaction makes a switch back due at once."""
        if (session := self._switched_session()) is not None:
            await self._save(_State(model=session.model))

    def _clear_to_type(self, session: SessionRecord, snapshot: str) -> bool:
        typed = pane_dialog.composer_input(snapshot)
        return (
            session.status is SessionStatus.IDLE
            and self._plugin.can_type_into(self._session_id)
            and typed is not None
            and typed.clear
            and not pane_dialog.shows_blocking_dialog(snapshot)
        )

    async def tick(self) -> None:
        """Switch back when the session is idle, its input box is empty and the
        wait is over."""
        session = self._switched_session()
        if session is None or session.model is None:
            return
        if session.status is not SessionStatus.IDLE:
            return
        state = self._state(session)
        if not state.due(datetime.now(UTC)):
            return
        label = model_label(self._runtime, session.backend, session.model)
        target = pane_target(session)
        transport = self._runtime.transport_for(session)
        if not isinstance(transport, TmuxTransport):
            return
        # The send lock keeps a message from landing among these keys.
        async with transport._input_lock(session):
            fresh = self._switched_session()
            try:
                snapshot = await self._runtime.tmux.capture_snapshot(target)
                if fresh is None or not self._clear_to_type(fresh, snapshot):
                    return
                switched = await self._pick(target, label)
                if not switched:
                    await self._close_picker(target)
            except TmuxError:
                switched = False
        now = datetime.now(UTC)
        if switched:
            # Holds the next try off until the transcript shows the pick.
            await self._save(
                state.model_copy(update={"next_try_at": now + _BACKOFF[0]})
            )
            return
        failed = state.counted(now)
        await self._save(failed)
        await self._runtime._record_system_event(
            self._session_id,
            f"Could not switch this session back to {label}; "
            + (
                "will try again later."
                if failed.next_try_at
                else "will try again after the next compaction."
            ),
        )

    async def _close_picker(self, target: str) -> None:
        """Close the selector or confirmation this opened, and nothing else: Esc
        on any other screen would reject a dialog or interrupt a turn."""
        for _ in range(4):
            snapshot = await self._runtime.tmux.capture_snapshot(target)
            if pane_dialog.classify(
                snapshot
            ) is not pane_dialog.PaneScreen.MODEL_SELECTOR and not pane_dialog.shows_switch_confirm(
                snapshot
            ):
                return
            await self._runtime.tmux.send_bytes(target, _ESC)
            await asyncio.sleep(self._poll_seconds)

    async def _pick(self, target: str, label: str) -> bool:
        tmux = self._runtime.tmux
        # Text and Enter go separately: in one burst the Enter can land after the
        # selector opens and save its highlighted row as the user's default.
        await tmux.send_bytes(target, b"/model")
        await asyncio.sleep(max(self._poll_seconds, 0.4))
        await tmux.send_bytes(target, b"\r")
        opened = chosen = False
        for _ in range(self._passes):
            await asyncio.sleep(self._poll_seconds)
            snapshot = await tmux.capture_snapshot(target)
            screen = pane_dialog.classify(snapshot)
            if screen is pane_dialog.PaneScreen.MODEL_DIALOG:
                return False
            if screen is pane_dialog.PaneScreen.MODEL_SELECTOR:
                opened = True
                if chosen:
                    continue
                options = pane_dialog.parse_model_selector(snapshot) or []
                row = picker_position(options, label)
                cursor = next(
                    (i for i, option in enumerate(options) if option.selected), None
                )
                if row is None or cursor is None:
                    return False
                if row == cursor:
                    await tmux.send_bytes(target, b"s")
                    chosen = True
                else:
                    step = _DOWN if row > cursor else _UP
                    await tmux.send_bytes(target, step * abs(row - cursor))
            elif pane_dialog.shows_switch_confirm(snapshot):
                await tmux.send_bytes(target, b"\r")
                chosen = True
            elif screen is pane_dialog.PaneScreen.OTHER and pane_dialog.composer_drawn(
                snapshot
            ):
                if chosen:
                    return True
                if opened:
                    return False  # closed without a choice
        return False
