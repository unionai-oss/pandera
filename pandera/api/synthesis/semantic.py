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

from enum import Enum
from typing import Any


class SemanticType(str, Enum):
    """Semantic category of a field, used to drive realistic generation.

    Each value is the category of one semantic data type (see
    :class:`pandera.dtypes.SemanticString`). Pandera derives it from a
    field's dtype and passes it to synthesis backends, which map it to a
    realistic provider; unmapped or infeasible categories cause a graceful
    fallback to hypothesis.
    """

    NAME = "name"
    FIRST_NAME = "first_name"
    LAST_NAME = "last_name"
    EMAIL = "email"
    PHONE_NUMBER = "phone_number"
    ADDRESS = "address"
    CITY = "city"
    STATE = "state"
    ZIP_CODE = "zip_code"
    COUNTRY = "country"
    COMPANY = "company"
    JOB = "job"
    CURRENCY = "currency"
    UUID = "uuid"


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


__all__ = ["SemanticType", "semantic_from_dtype"]
