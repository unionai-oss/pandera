"""Generate ``DataFrameModel`` class source from a :class:`DataFrameSchema`."""

from __future__ import annotations

import keyword
import warnings
from typing import Any, Literal

from pandera import dtypes
from pandera.api.checks import Check
from pandera.io._minimal import COLUMN_DEFAULTS, DF_SCHEMA_DEFAULTS

BackendId = Literal["pandas", "polars", "ibis", "pyspark"]

# Check.name (builtin) -> Field keyword on :func:`~pandera.api.dataframe.model_components.Field`.
_CHECK_NAME_TO_FIELD: dict[str, str] = {
    "equal_to": "eq",
    "not_equal_to": "ne",
    "greater_than": "gt",
    "greater_than_or_equal_to": "ge",
    "less_than": "lt",
    "less_than_or_equal_to": "le",
    "in_range": "in_range",
    "between": "between",
    "isin": "isin",
    "notin": "notin",
    "str_contains": "str_contains",
    "str_endswith": "str_endswith",
    "str_matches": "str_matches",
    "str_length": "str_length",
    "str_startswith": "str_startswith",
    "unique_values_eq": "unique_values_eq",
}

_BACKEND_IMPORTS: dict[BackendId, str] = {
    "pandas": (
        "import pandas as pd\n"
        "import pandera.pandas as pa\n"
        "from pandera.typing import Series\n"
    ),
    "polars": ("import pandera.polars as pa\n"),
    "ibis": ("import pandera.ibis as pa\n"),
    "pyspark": ("import pandera.pyspark as pa\n"),
}


# Scalar dtype families that map to a simple annotation. Matching the dtype
# text against keywords below is only reliable for these: the text of a
# nested or parametrized dtype also spells out its parameters, e.g.
# ``List(Int64)``, ``interval[int64]`` or ``Enum(categories=['mint'])``.
_SIMPLE_DTYPE_BASES = (
    dtypes.Int,
    dtypes.Float,
    dtypes.Decimal,
    dtypes.Bool,
    dtypes.String,
    dtypes.Binary,
    dtypes.Date,
    dtypes.Timedelta,
)


def _is_simple_dtype(dtype: Any) -> bool:
    if str(dtype).lower() == "object":
        # object columns keep their existing ``str`` annotation
        return True
    return isinstance(dtype, dtypes.DataType) and any(
        dtypes.is_subdtype(dtype, base) for base in _SIMPLE_DTYPE_BASES
    )


def _polars_dtype_source(pl_dtype: Any) -> str:
    """Python source that rebuilds a polars dtype, e.g. ``pl.List(pl.Int64)``.

    Used where a model annotation needs the exact dtype: the bare class
    (``pl.Struct``, ``pl.Enum``, ...) can't be coerced to.
    """
    import polars as pl

    if isinstance(pl_dtype, pl.List):
        return f"pl.List({_polars_dtype_source(pl_dtype.inner)})"
    if isinstance(pl_dtype, pl.Array):
        inner = _polars_dtype_source(pl_dtype.inner)
        return f"pl.Array({inner}, shape={pl_dtype.shape!r})"
    if isinstance(pl_dtype, pl.Struct):
        fields = ", ".join(
            f"{field.name!r}: {_polars_dtype_source(field.dtype)}"
            for field in pl_dtype.fields
        )
        return f"pl.Struct({{{fields}}})"
    if isinstance(pl_dtype, pl.Enum):
        return f"pl.Enum({pl_dtype.categories.to_list()!r})"
    if isinstance(pl_dtype, pl.Datetime):
        return f"pl.Datetime({pl_dtype.time_unit!r}, {pl_dtype.time_zone!r})"
    if isinstance(pl_dtype, pl.Duration):
        return f"pl.Duration({pl_dtype.time_unit!r})"
    if isinstance(pl_dtype, pl.Decimal):
        return f"pl.Decimal({pl_dtype.precision!r}, {pl_dtype.scale!r})"
    return f"pl.{pl_dtype.base_type().__name__}"


def _dtype_to_simple_annotation(dtype: Any, backend: BackendId) -> str:
    """Map an engine dtype to a simple typing annotation string."""
    if dtype is None:
        return "Any"
    if not _is_simple_dtype(dtype):
        # ``Any`` is not a valid polars model annotation, while a polars
        # dtype is, so rebuild the exact dtype for that backend.
        pl_dtype = getattr(dtype, "type", None)
        if backend == "polars" and pl_dtype is not None:
            return _polars_dtype_source(pl_dtype)
        return "Any"
    s = str(dtype).lower()
    if "int" in s:
        return "int"
    if "float" in s or "double" in s or "decimal" in s:
        return "float"
    if "bool" in s:
        return "bool"
    if (
        "str" in s
        or "string" in s
        or "utf8" in s
        or "object" in s
        or "binary" in s
    ):
        return "str"
    if "datetime" in s or "timestamp" in s or "date" in s:
        # only the pandas backend has a dataframe-library-specific scalar
        # type for temporal columns; other backends use stdlib datetime.
        return "pd.Timestamp" if backend == "pandas" else "datetime.datetime"
    if "timedelta" in s or "duration" in s:
        return "pd.Timedelta" if backend == "pandas" else "datetime.timedelta"
    return "Any"


def _column_annotation(dtype: Any, backend: BackendId) -> str:
    inner = _dtype_to_simple_annotation(dtype, backend)
    if backend == "pandas":
        return f"Series[{inner}]"
    return inner


def _in_range_field_value(stats: dict[str, Any]) -> str:
    keys = {"min_value", "max_value", "include_min", "include_max"}
    if not stats:
        return "{}"
    if set(stats.keys()) <= keys:
        mv = stats.get("min_value")
        xv = stats.get("max_value")
        imn = stats.get("include_min", True)
        imx = stats.get("include_max", True)
        if imn is True and imx is True:
            return f"({mv!r}, {xv!r})"
    return repr(stats)


def _str_length_field_value(stats: dict[str, Any]) -> str:
    ev = stats.get("exact_value")
    if ev is not None:
        return repr(ev)
    mv = stats.get("min_value")
    xv = stats.get("max_value")
    if mv is not None and xv is not None:
        return f"({mv!r}, {xv!r})"
    if mv is not None:
        return f"({mv!r},)"
    if xv is not None:
        return f"(None, {xv!r})"
    return repr(stats)


def _field_kwarg_for_check(check: Check) -> tuple[str, str] | None:
    """One ``Field`` keyword from a :class:`~pandera.api.checks.Check`."""
    fname = _CHECK_NAME_TO_FIELD.get(check.name)  # type: ignore[arg-type]
    if fname is None:
        warnings.warn(
            f"Check `{check.name}` has no Field() equivalent; skipped in model script.",
            UserWarning,
            stacklevel=3,
        )
        return None
    st = dict(check.statistics) if check.statistics else {}

    if check.name == "in_range":
        return fname, _in_range_field_value(st)
    if check.name == "str_length":
        return fname, _str_length_field_value(st)
    if check.name == "between":
        return fname, repr(st)
    if check.name == "isin":
        vals = st.get("allowed_values")
        if vals is None:
            vals = st.get("values")
        return fname, repr(vals)
    if check.name == "notin":
        vals = st.get("forbidden_values")
        if vals is None:
            vals = st.get("allowed_values")
        if vals is None:
            vals = st.get("values")
        return fname, repr(vals)
    if check.name in ("str_contains", "str_matches"):
        return fname, repr(st.get("pattern"))
    if check.name in ("str_endswith", "str_startswith"):
        val = st.get("string")
        if val is None:
            val = st.get("pattern")
        return fname, repr(val)
    if check.name in ("equal_to", "not_equal_to"):
        return fname, repr(st.get("value"))
    if check.name in ("greater_than", "greater_than_or_equal_to"):
        return fname, repr(st.get("min_value"))
    if check.name in ("less_than", "less_than_or_equal_to"):
        return fname, repr(st.get("max_value"))
    if check.name == "unique_values_eq":
        return fname, repr(st.get("values"))

    return fname, repr(st)


def _format_field_from_column(
    column: Any, *, minimal: bool, alias: str | None = None
) -> str:
    """``Field(...)`` string for a schema column, or empty if defaults only."""
    parts: list[str] = []
    if alias is not None:
        parts.append(f"alias={alias!r}")
    for check in column.checks or []:
        try:
            in_registry = check in Check
        except TypeError:
            in_registry = False
        if not in_registry:
            warnings.warn(
                f"Check `{getattr(check, 'name', check)}` is not a registered "
                "builtin; skipped in model script.",
                UserWarning,
                stacklevel=3,
            )
            continue
        kw = _field_kwarg_for_check(check)
        if kw:
            parts.append(f"{kw[0]}={kw[1]}")

    for attr in (
        "nullable",
        "unique",
        "coerce",
        "required",
        "regex",
        "title",
        "description",
    ):
        if not hasattr(column, attr):
            continue
        val = getattr(column, attr)
        default = COLUMN_DEFAULTS.get(attr)
        if minimal and default is not None and val == default:
            continue
        if val is None and attr in ("title", "description"):
            continue
        parts.append(f"{attr}={val!r}")

    if not parts:
        return ""
    inner = ", ".join(parts)
    return f"pa.Field({inner})"


def _attribute_name_and_alias(col_name: Any) -> tuple[str, str | None]:
    """Class-attribute name for a column label, plus an ``alias`` if needed.

    Column labels are arbitrary (spaces, punctuation, non-strings), while
    model attributes must be valid Python identifiers accepted as fields by
    :class:`DataFrameModel` (not starting with ``_`` and not ``Config``).
    When they differ, the original label is preserved through
    ``Field(alias=...)``.
    """
    label = str(col_name)
    if (
        label.isidentifier()
        and not keyword.iskeyword(label)
        and not label.startswith("_")
        and label != "Config"
    ):
        return label, None
    sanitized = "".join(ch if f"_{ch}".isidentifier() else "_" for ch in label)
    if not sanitized:
        sanitized = "col"
    elif sanitized.startswith("_"):
        sanitized = f"col{sanitized}"
    elif not sanitized.isidentifier():
        sanitized = f"col_{sanitized}"
    if keyword.iskeyword(sanitized) or sanitized == "Config":
        sanitized = f"{sanitized}_"
    return sanitized, label


def _config_class_body(schema: Any) -> str:
    lines: list[str] = []
    for key in sorted(DF_SCHEMA_DEFAULTS.keys()):
        if not hasattr(schema, key):
            continue
        val = getattr(schema, key)
        if val == DF_SCHEMA_DEFAULTS[key]:
            continue
        lines.append(f"        {key} = {val!r}")
    if not lines:
        return ""
    return "\n    class Config:\n" + "\n".join(lines) + "\n"


def to_dataframe_model_script(
    dataframe_schema: Any,
    backend: BackendId,
    *,
    minimal: bool = True,
    class_name: str | None = None,
) -> str:
    """Return Python source defining a :class:`DataFrameModel` subclass."""
    name = class_name or (
        dataframe_schema.name if dataframe_schema.name else "GeneratedModel"
    )
    if not name.isidentifier():
        name = "GeneratedModel"

    col_lines: list[str] = []
    for col_name, column in dataframe_schema.columns.items():
        ann = _column_annotation(column.dtype, backend)
        # column labels that aren't valid Python identifiers can't be class
        # attribute names; emit a safe attribute name plus ``alias``.
        attr_name, alias = _attribute_name_and_alias(col_name)
        field_s = _format_field_from_column(
            column, minimal=minimal, alias=alias
        )
        if field_s:
            col_lines.append(f"    {attr_name}: {ann} = {field_s}")
        else:
            col_lines.append(f"    {attr_name}: {ann}")

    cfg = _config_class_body(dataframe_schema)
    fields_block = "\n".join(col_lines) if col_lines else "    pass"
    body = f"class {name}(pa.DataFrameModel):\n"
    if cfg:
        body += cfg
    body += fields_block + "\n"

    # only import what the annotations actually reference, so the emitted
    # script imports cleanly (and stays pandas-free for non-pandas backends).
    preamble = ""
    if "datetime." in body:
        preamble += "import datetime\n"
    if ": Any" in body or "[Any]" in body:
        preamble += "from typing import Any\n"
    if ("pd.Timestamp" in body or "pd.Timedelta" in body) and (
        "import pandas as pd" not in _BACKEND_IMPORTS[backend]
    ):
        preamble += "import pandas as pd\n"
    if ": pl." in body:
        preamble += "import polars as pl\n"

    return f"{preamble}{_BACKEND_IMPORTS[backend]}\n\n{body}"
