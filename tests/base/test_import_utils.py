"""Tests for optional-dependency import hints."""

import pytest

from pandera.import_utils import require_optional_dependency


def test_require_optional_dependency_returns_installed_module():
    module = require_optional_dependency("json", "io")
    assert module.__name__ == "json"


def test_require_optional_dependency_missing_module_hint():
    with pytest.raises(
        ModuleNotFoundError, match=r"pip install 'pandera\[polars\]'"
    ) as exc_info:
        require_optional_dependency(
            "pandera_missing_optional_dep_xyz", "polars"
        )
    # ModuleNotFoundError (an ImportError subclass) with ``name`` set to
    # the missing top-level package lets pytest.importorskip skip tests
    # for absent optional backends instead of erroring at collection.
    assert isinstance(exc_info.value, ImportError)
    assert exc_info.value.name == "pandera_missing_optional_dep_xyz"


def test_require_optional_dependency_missing_dotted_module_name():
    with pytest.raises(ModuleNotFoundError) as exc_info:
        require_optional_dependency(
            "pandera_missing_optional_dep_xyz.submodule", "polars"
        )
    assert exc_info.value.name == "pandera_missing_optional_dep_xyz"


def test_require_optional_dependency_preserves_nested_missing_dep(
    monkeypatch,
):
    """A broken installed package keeps its original error, not the hint."""

    def fake_import(module_name):
        raise ModuleNotFoundError(
            "No module named 'some_nested_dep'", name="some_nested_dep"
        )

    monkeypatch.setattr(
        "pandera.import_utils.importlib.import_module", fake_import
    )
    with pytest.raises(ModuleNotFoundError, match="some_nested_dep"):
        require_optional_dependency("polars", "polars")
