"""Unit tests for granular control based on validation depth."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from pandera.backends.base import CoreCheckResult
from pandera.config import (
    CONFIG,
    ValidationDepth,
    ValidationScope,
    config_context,
    reset_config_context,
)
from pandera.validation_depth import validate_scope


def custom_backend():
    class CustomBackend:
        # pylint: disable=unused-argument
        @validate_scope(ValidationScope.SCHEMA)
        def check_schema(self, check_obj):
            # core check result is passed as True when validation scope doesn't
            # include schema checks
            return CoreCheckResult(passed=False)

        # pylint: disable=unused-argument
        @validate_scope(ValidationScope.DATA)
        def check_data(self, check_obj):
            # core check result is passed as True when validation scope doesn't
            # include data checks
            return CoreCheckResult(passed=False)

    return CustomBackend()


@pytest.mark.parametrize(
    "validation_depth,expected",
    [
        [ValidationDepth.SCHEMA_ONLY, [False, True]],
        [ValidationDepth.DATA_ONLY, [True, False]],
        [ValidationDepth.SCHEMA_AND_DATA, [False, False]],
        [None, [False, False]],
        # a string names the same depth: config_context coerces it, so the
        # gate behaves identically to the enum member. Left un-coerced these
        # would all read [False, False] -- gating silently off.
        ["SCHEMA_ONLY", [False, True]],
        ["DATA_ONLY", [True, False]],
        ["SCHEMA_AND_DATA", [False, False]],
    ],
)
def test_validate_scope(validation_depth, expected):
    with config_context(validation_depth=validation_depth):
        backend = custom_backend()
        schema_result = backend.check_schema("foo")
        data_result = backend.check_data("foo")
        results = [schema_result.passed, data_result.passed]
        assert results == expected


def test_validate_scope_rejects_unknown_validation_depth():
    """An unknown depth must fail loudly rather than disable every gate."""
    with pytest.raises(ValueError, match="not a valid ValidationDepth"):
        with config_context(validation_depth="SCHEMA_ONLY_TYPO"):
            pass


def _gate_results():
    """Which scoped checks ran (False) or were skipped (True)."""
    backend = custom_backend()
    return [
        backend.check_schema("foo").passed,
        backend.check_data("foo").passed,
    ]


def test_validate_scope_follows_nested_config_context():
    """The gate reads the innermost context and the outer one on exit."""
    assert _gate_results() == [False, False]
    with config_context(validation_depth=ValidationDepth.SCHEMA_ONLY):
        assert _gate_results() == [False, True]
        with config_context(validation_depth=ValidationDepth.DATA_ONLY):
            assert _gate_results() == [True, False]
        assert _gate_results() == [False, True]
    assert _gate_results() == [False, False]


def test_validate_scope_follows_reset_config_context():
    """A depth set on the global config reaches the gate after a reset."""
    original = CONFIG.validation_depth
    try:
        CONFIG.validation_depth = ValidationDepth.SCHEMA_ONLY
        reset_config_context()
        assert _gate_results() == [False, True]
    finally:
        CONFIG.validation_depth = original
        reset_config_context()
    assert _gate_results() == [False, False]


def test_validate_scope_is_thread_isolated():
    """Each thread's gate sees only its own config context."""
    depths = [
        ValidationDepth.SCHEMA_ONLY,
        ValidationDepth.DATA_ONLY,
        ValidationDepth.SCHEMA_AND_DATA,
    ]
    expected = [[False, True], [True, False], [False, False]]
    inside = Barrier(len(depths), timeout=5)

    def worker(depth):
        with config_context(validation_depth=depth):
            # every thread holds its context open at once
            inside.wait()
            results = _gate_results()
            inside.wait()
        return results

    with ThreadPoolExecutor(max_workers=len(depths)) as pool:
        assert list(pool.map(worker, depths)) == expected
    assert _gate_results() == [False, False]


def test_validate_scope_is_asyncio_task_isolated():
    """Each asyncio task's gate sees only its own config context."""

    async def task(depth, entered, release):
        with config_context(validation_depth=depth):
            entered.set()
            await release.wait()
            return _gate_results()

    async def main():
        entered = [asyncio.Event(), asyncio.Event()]
        release = asyncio.Event()
        tasks = [
            asyncio.create_task(
                task(ValidationDepth.SCHEMA_ONLY, entered[0], release)
            ),
            asyncio.create_task(
                task(ValidationDepth.DATA_ONLY, entered[1], release)
            ),
        ]
        for event in entered:
            await event.wait()
        # both contexts are open; the event loop's own context is untouched
        outer = _gate_results()
        release.set()
        return outer, await asyncio.gather(*tasks)

    outer, results = asyncio.run(main())
    assert outer == [False, False]
    assert results == [[False, True], [True, False]]
