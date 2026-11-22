"""Read replay state at frame boundaries without changing the clock or fixture inputs."""

from collections.abc import Callable, Collection
from datetime import datetime
from pathlib import Path

import pytest

from drover.core.store import StateStore
from drover.research import replay
from drover.research.replay import ReplayFrame


def observe_before_frames[T](
    monkeypatch: pytest.MonkeyPatch,
    times: Collection[datetime],
    read: Callable[[StateStore], T],
) -> dict[datetime, T]:
    """Capture committed store state before the next frame's inputs can be applied."""
    snapshots: dict[datetime, T] = {}
    store: StateStore

    class ObservedStore(replay.StateStore):
        def __init__(self, path: Path, *, read_only: bool = False, immutable: bool = False) -> None:
            super().__init__(path, read_only=read_only, immutable=immutable)
            nonlocal store
            store = self

    class ObservedBroker(replay.ReplayBroker):
        def apply_market_data(self, frame: ReplayFrame) -> None:
            if frame.at in times:
                snapshots[frame.at] = read(store)
            super().apply_market_data(frame)

    monkeypatch.setattr(replay, "StateStore", ObservedStore)
    monkeypatch.setattr(replay, "ReplayBroker", ObservedBroker)
    return snapshots
