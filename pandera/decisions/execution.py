"""Bounded concurrent fan-out over rows.

One request per (row, question group), dispatched concurrently under a
semaphore and a token bucket sized to the provider's published limits. Results
are restored to input order: a parser must return a frame whose index lines up
with its input, since the answers are joined onto an existing dataframe.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pandera.decisions.primitives import Decision, ProviderLimits


class StateTooLongError(ValueError):
    """A row's state is larger than the provider's model accepts."""


class TokenBucket:
    """Paces requests against a rate limit.

    Two independent budgets -- requests per minute and tokens per second --
    because providers publish both and either can be the binding constraint.
    """

    def __init__(
        self,
        requests_per_minute: int | None = None,
        tokens_per_second: int | None = None,
    ):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_second = tokens_per_second
        self._request_allowance = float(requests_per_minute or 0)
        self._token_allowance = float(tokens_per_second or 0)
        self._last = time.monotonic()
        self._lock: asyncio.Lock | None = None
        self.waits = 0

    async def acquire(self, tokens: int = 0) -> None:
        if self.requests_per_minute is None and self.tokens_per_second is None:
            return
        if self._lock is None:
            self._lock = asyncio.Lock()

        # A single request is charged at most what one full bucket holds, never
        # more. Without this a request larger than ``tokens_per_second`` would
        # wait for an allowance that can never refill past that cap, and this
        # loop would spin forever. Any hard upper bound on a *state* -- when a
        # provider declares one -- is enforced by the caller's
        # ``max_state_tokens`` check before this is reached, so an oversized
        # request only reaches here when no hard maximum was declared, in
        # which case it is paced rather than rejected.
        charge = (
            tokens
            if self.tokens_per_second is None
            else min(tokens, float(self.tokens_per_second))
        )

        async with self._lock:
            while True:
                now = time.monotonic()
                elapsed = now - self._last
                self._last = now
                if self.requests_per_minute is not None:
                    self._request_allowance = min(
                        float(self.requests_per_minute),
                        self._request_allowance
                        + elapsed * self.requests_per_minute / 60.0,
                    )
                if self.tokens_per_second is not None:
                    self._token_allowance = min(
                        float(self.tokens_per_second),
                        self._token_allowance
                        + elapsed * self.tokens_per_second,
                    )

                request_ok = (
                    self.requests_per_minute is None
                    or self._request_allowance >= 1
                )
                token_ok = (
                    self.tokens_per_second is None
                    or self._token_allowance >= charge
                )
                if request_ok and token_ok:
                    if self.requests_per_minute is not None:
                        self._request_allowance -= 1
                    if self.tokens_per_second is not None:
                        self._token_allowance -= charge
                    return

                self.waits += 1
                await asyncio.sleep(0.01)


def estimate_tokens(state: Any) -> int:
    """Rough token count for a state, for rate-limiting purposes only.

    Four characters per token is the usual English approximation. It does not
    need to be exact -- it paces requests, it does not bill them.
    """
    return max(1, len(str(state)) // 4)


async def gather_decisions(
    states: Sequence[Any],
    decide: Callable[[Any], Awaitable[Mapping[str, Decision]]],
    limits: ProviderLimits,
    on_error: str = "raise",
) -> list[Mapping[str, Decision] | None]:
    """Answer every state concurrently, preserving input order."""
    semaphore = asyncio.Semaphore(max(1, limits.max_concurrency))
    bucket = TokenBucket(
        requests_per_minute=limits.requests_per_minute,
        tokens_per_second=limits.tokens_per_second,
    )

    async def one(index: int, state: Any) -> Mapping[str, Decision] | None:
        async with semaphore:
            tokens = estimate_tokens(state)
            try:
                # Named by row, before dispatch -- and before the rate limiter,
                # which could otherwise block forever on a request the provider
                # would reject outright -- rather than surfacing as a provider's
                # HTTP error or, worse, as a silently truncated state.
                # ``estimate_tokens`` undercounts if anything, so this errs
                # toward letting a borderline row through.
                if (
                    limits.max_state_tokens is not None
                    and tokens > limits.max_state_tokens
                ):
                    raise StateTooLongError(
                        f"row {index}: the state is about {tokens} tokens, "
                        f"over the {limits.max_state_tokens} this provider "
                        "accepts. Shorten what the column reads from."
                    )
                await bucket.acquire(tokens)
                return await decide(state)
            except Exception:
                if on_error == "raise":
                    raise
                # "null" and "drop" both need the row marked as unanswered;
                # what happens to it afterwards is the caller's business.
                return None

    # ``gather`` preserves the order of its arguments regardless of completion
    # order, which is what keeps answers aligned with rows.
    return list(
        await asyncio.gather(
            *(one(index, state) for index, state in enumerate(states))
        )
    )


def run_sync(coro: Awaitable[Any]) -> Any:
    """Run a coroutine from synchronous code.

    Parsers run inside ``schema.validate``, which may itself be called from
    inside a running event loop (a notebook, an async web handler). Creating a
    nested loop is not allowed, so in that case the work is handed to a worker
    thread with its own loop. Where threads aren't available (Pyodide, i.e.
    Python in the browser, whose event loop is always running), it runs on a
    private loop in the current thread instead; see :func:`_run_in_place`.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]

    if sys.platform == "emscripten":
        return _run_in_place(coro, loop)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()  # type: ignore[arg-type]


class _NoIOSelector:
    """Selector for :class:`_InPlaceLoop`: waits for timers, never for I/O."""

    def select(self, timeout: float | None = None) -> list:
        if timeout is None:
            # Nothing is scheduled, so the coroutine is waiting on something
            # only the outer loop can deliver (e.g. a browser fetch).
            raise RuntimeError(
                "pandera.decisions can't wait for I/O from the outer event "
                "loop while running synchronously. In Pyodide, use a provider "
                "that doesn't await browser APIs, or validate outside a "
                "running event loop."
            )
        if timeout > 0:
            time.sleep(timeout)
        return []

    def close(self) -> None:
        pass


class _InPlaceLoop(asyncio.BaseEventLoop):
    """An event loop that runs callbacks and timers, without any I/O."""

    def __init__(self) -> None:
        super().__init__()
        self._selector = _NoIOSelector()

    def _process_events(self, event_list: list) -> None:
        pass

    def _write_to_self(self) -> None:
        pass


def _run_in_place(coro: Awaitable[Any], outer: asyncio.AbstractEventLoop):
    """Run *coro* to completion on a private loop, inside *outer*'s thread.

    Blocks the outer loop until done: fine for the pure-asyncio fan-out in
    :func:`gather_decisions` (semaphores, locks, ``asyncio.sleep``).
    The outer loop's running state and current task are set aside while the
    private loop runs, and restored afterwards.
    """
    from asyncio import events, tasks

    swap = getattr(tasks, "_swap_current_task", None)  # Python >= 3.12
    loop = _InPlaceLoop()
    outer_task = swap(outer, None) if swap else None
    events._set_running_loop(None)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()
        events._set_running_loop(outer)
        if swap:
            swap(outer, outer_task)
