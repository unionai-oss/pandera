"""Utility functions for importing optional dependencies."""

import importlib
from collections.abc import Callable
from functools import wraps
from types import ModuleType
from typing import TypeVar, cast

F = TypeVar("F", bound=Callable)


def strategy_import_error(fn: F) -> F:
    """Decorator to generate input error if dependency is missing."""

    @wraps(fn)
    def _wrapper(*args, **kwargs):
        try:
            import hypothesis
        except ImportError as exc:
            raise ImportError(
                'Strategies for generating data requires "hypothesis" to be \n'
                "installed. You can install pandera together with the strategies \n"
                "dependencies with:\n"
                "pip install pandera[strategies]"
            ) from exc

        return fn(*args, **kwargs)

    return cast(F, _wrapper)


def require_optional_dependency(module_name: str, extra: str) -> ModuleType:
    """Import an optional dependency or raise an install hint.

    Only a missing top-level package is converted into the hint. If the
    package is installed but one of its own dependencies is missing, the
    original error is preserved so broken installs stay diagnosable.
    """
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name.split(".")[0]:
            raise
        raise ModuleNotFoundError(
            f"This pandera API requires the '{module_name}' package, "
            "which is not installed. Install it with: "
            f"pip install 'pandera[{extra}]'",
            name=module_name.split(".")[0],
        ) from exc
