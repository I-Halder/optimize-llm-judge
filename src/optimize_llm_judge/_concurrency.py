"""Bounded, cancellable concurrency for model requests."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["run_bounded", "check_cancelled", "interruptible_sleep"]

_state = threading.local()


def check_cancelled() -> None:
    """Raise ``CancelledError`` if the calling worker's batch was interrupted."""
    ev = getattr(_state, "cancel", None)
    if ev is not None and ev.is_set():
        raise CancelledError("cancelled")


def interruptible_sleep(seconds: float) -> None:
    """``time.sleep`` that ends early (with ``CancelledError``) when the batch is interrupted."""
    ev = getattr(_state, "cancel", None)
    if ev is None:
        time.sleep(seconds)
    elif ev.wait(seconds):
        raise CancelledError("cancelled")


def _call(ev: threading.Event, fn: Callable[[T], R], item: T) -> R:
    _state.cancel = ev
    try:
        check_cancelled()
        return fn(item)
    finally:
        _state.cancel = None


def run_bounded(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    concurrency: int,
    on_result: Callable[[int, R | None, BaseException | None], Any],
) -> None:
    """Call ``fn(item)`` for every item with at most ``concurrency`` calls running.

    ``on_result(index, result, error)`` runs in the calling thread as calls
    finish (``error`` is the exception ``fn`` raised, else ``None``). At most
    ``2 * concurrency`` calls are queued at any time. If ``on_result`` raises,
    or the caller is interrupted (Ctrl-C), queued calls are cancelled, running
    calls are told to stop (their retry loops and backoff waits end at the
    next check), and the exception propagates.
    """
    it = iter(enumerate(items))
    if concurrency <= 1:
        for i, item in it:
            try:
                res, err = fn(item), None
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                res, err = None, exc
            on_result(i, res, err)
        return
    ev = threading.Event()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    in_flight: dict[Future, int] = {}

    def submit_next() -> bool:
        try:
            i, item = next(it)
        except StopIteration:
            return False
        in_flight[pool.submit(_call, ev, fn, item)] = i
        return True

    try:
        for _ in range(2 * concurrency):
            if not submit_next():
                break
        while in_flight:
            done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in done:
                i = in_flight.pop(fut)
                try:
                    res, err = fut.result(), None
                except Exception as exc:  # noqa: BLE001 - reported to the caller
                    res, err = None, exc
                on_result(i, res, err)
                submit_next()
    except BaseException:
        ev.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
