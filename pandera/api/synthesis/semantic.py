"""Semantic categories for realistic data synthesis.

A generator cannot tell from ``str`` alone whether a column holds a *name*,
an *email* or a *zip code*. Schemas say so with a semantic string data type,
e.g. :class:`pandera.dtypes.Name` or :class:`pandera.dtypes.ZipCode`.
:class:`SemanticType` enumerates the categories that synthesis backends
receive through :meth:`FieldGenerator.generate`.

The semantic category only matters for synthesis: a semantic dtype validates
exactly like a plain string. If a backend cannot translate a category, it
falls back to the default (pure-``hypothesis``) path.
"""

from __future__ import annotations

import sys
import warnings
from enum import Enum
from types import FrameType
from typing import Any


class SemanticType(str, Enum):
    """Semantic category of a field, used to drive realistic generation.

    Derived from a field's semantic data type (see
    :class:`pandera.dtypes.SemanticString`) and passed to synthesis backends.
    A backend maps each value to a realistic provider; unmapped or infeasible
    categories cause a graceful fallback to hypothesis.
    """

    NAME = "name"
    FIRST_NAME = "first_name"
    LAST_NAME = "last_name"
    EMAIL = "email"
    PHONE = "phone"
    ADDRESS = "address"
    CITY = "city"
    STATE = "state"
    POSTAL_CODE = "postal_code"
    COUNTRY = "country"
    COMPANY = "company"
    JOB = "job"
    DATE = "date"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    CURRENCY = "currency"
    UUID = "uuid"


def coerce_semantic(
    semantic: SemanticType | str | None,
) -> SemanticType | None:
    """Coerce a ``semantic`` value into a :class:`SemanticType` or ``None``.

    ``None`` passes through unchanged; strings are validated against the enum
    (raising ``ValueError`` for unknown values so schema authors fail fast at
    definition time).

    :param semantic: a :class:`SemanticType`, its string value, or ``None``.
    :returns: the canonical :class:`SemanticType`, or ``None``.
    :raises ValueError: if ``semantic`` is an unrecognised string.
    """
    if semantic is None:
        return None
    if isinstance(semantic, SemanticType):
        return semantic
    return SemanticType(semantic)


def semantic_from_dtype(pandera_dtype: Any) -> SemanticType | None:
    """Return the semantic category of a semantic string data type.

    :param pandera_dtype: a pandera data type (class or instance).
    :returns: the :class:`SemanticType` it carries, or ``None`` for a data
        type without one.
    """
    value = getattr(pandera_dtype, "semantic", None)
    if not isinstance(value, str) or not value:
        return None
    try:
        return SemanticType(value)
    except ValueError:
        return None


def resolve_semantic(
    semantic: SemanticType | str | None, pandera_dtype: Any
) -> SemanticType | None:
    """Return the semantic category to synthesize a field with.

    An explicit ``semantic`` (the deprecated keyword) wins; otherwise the
    category comes from ``pandera_dtype``.
    """
    explicit = coerce_semantic(semantic)
    if explicit is not None:
        return explicit
    return semantic_from_dtype(pandera_dtype)


#: deprecated ``semantic=`` value -> replacement semantic dtype name
_SEMANTIC_DTYPE_NAMES = {
    SemanticType.NAME: "Name",
    SemanticType.FIRST_NAME: "FirstName",
    SemanticType.LAST_NAME: "LastName",
    SemanticType.EMAIL: "Email",
    SemanticType.PHONE: "PhoneNumber",
    SemanticType.ADDRESS: "Address",
    SemanticType.CITY: "City",
    SemanticType.STATE: "State",
    SemanticType.POSTAL_CODE: "ZipCode",
    SemanticType.COUNTRY: "Country",
    SemanticType.COMPANY: "Company",
    SemanticType.JOB: "Job",
    SemanticType.CURRENCY: "Currency",
    SemanticType.UUID: "UUID",
}


def _user_stacklevel() -> int:
    """Return the ``stacklevel`` of the first caller outside pandera."""
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module != "pandera" and not module.startswith("pandera."):
            return level
        frame = frame.f_back
        level += 1
    return level


def deprecated_semantic(
    semantic: SemanticType | str | None,
) -> SemanticType | None:
    """Coerce the deprecated ``semantic=`` keyword, warning when it is used.

    The warning points at the first caller outside pandera.

    :param semantic: the value passed to ``semantic=``.
    :returns: the canonical :class:`SemanticType`, or ``None``.
    """
    if semantic is None:
        return None
    value = coerce_semantic(semantic)
    assert value is not None
    dtype_name = _SEMANTIC_DTYPE_NAMES.get(value)
    if dtype_name is not None:
        hint = (
            f"Use the semantic data type instead: pass "
            f"`dtype=pandera.dtypes.{dtype_name}` to the column, or annotate "
            f"the DataFrameModel field with `pandera.dtypes.{dtype_name}` "
            f"(e.g. `Series[pandera.dtypes.{dtype_name}]` for pandas)."
        )
    else:
        hint = (
            f"There is no semantic data type for {value.value!r}: use the "
            "matching pandera data type (e.g. Date, Timestamp or Bool) "
            "instead."
        )
    warnings.warn(
        f"The `semantic` argument is deprecated and will be removed in a "
        f"future release. {hint}",
        FutureWarning,
        stacklevel=_user_stacklevel(),
    )
    return value


__all__ = [
    "SemanticType",
    "coerce_semantic",
    "resolve_semantic",
    "semantic_from_dtype",
]
