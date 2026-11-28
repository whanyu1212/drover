"""Cancellation-safe worker-thread execution helpers."""

import asyncio
import contextvars
import logging
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)


class _DroppedBeforeStart(Exception):
    """Raised when a queued non-required worker is cancelled before running."""


async def finish_in_thread[T](work: Callable[[], T], *, required: bool) -> T:
    """Run `work` in a worker thread and, once it has started, wait for it even if cancelled.

    A cancelled `asyncio.to_thread` returns at once while its thread keeps running, so a caller
    holding a lock around the call would release it before the worker's writes land. Here a
    cancellation is re-raised only after a started worker is done. A worker still queued behind
    a busy executor is dropped on cancellation, unless `required`, when it is waited for too.
    """
    start_gate = threading.Lock()
    started = False
    dropped = False

    def gated_work() -> T:
        nonlocal started
        with start_gate:
            if dropped:
                raise _DroppedBeforeStart
            started = True
        return work()

    # An executor future rather than a task: loop shutdown cancels every task, and a required
    # write has to outlive that too.
    worker = asyncio.get_running_loop().run_in_executor(
        None, contextvars.copy_context().run, gated_work
    )
    cancellation: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            # Unlike awaiting the worker, `wait` leaves it running when this task is cancelled.
            await asyncio.wait([worker])
        except asyncio.CancelledError as err:
            cancellation = err
            if required:
                continue
            with start_gate:
                dropped = not started
            # A worker that already failed without starting falls through to be reported.
            if dropped and worker.cancel():
                raise
    failure = None if worker.cancelled() else worker.exception()
    if isinstance(failure, _DroppedBeforeStart):
        assert cancellation is not None
        raise cancellation
    if worker.cancelled() or isinstance(failure, asyncio.CancelledError):
        # Callers take a cancellation raised from here to mean the work is done, so one that
        # came from the executor or from the work itself must not look like it.
        raise RuntimeError(f"{work} was cancelled before it finished") from failure
    if cancellation is None:
        return worker.result()
    if failure is not None:
        logger.error("%s failed while its caller was being cancelled", work, exc_info=failure)
        raise cancellation from failure
    raise cancellation
