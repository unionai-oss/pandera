"""Tests for optional-dependency import hints."""

import pytest

from pandera.import_utils import require_optional_dependency


def test_require_optional_dependency_returns_installed_module():
    module = require_optional_dependency("json", "io")
    assert module.__name__ == "json"


def test_require_optional_dependency_missing_module_hint():
    with pytest.raises(
        ImportError, match=r"pip install 'pandera\[polars\]'"
    ):
        require_optional_dependency(
            "pandera_missing_optional_dep_xyz", "polars"
        )
