"""Unit tests for polars check class."""

import datetime as dt

import polars as pl
import pytest

import pandera.polars as pa
from pandera.config import CONFIG
from pandera.constants import CHECK_OUTPUT_KEY


@pytest.fixture
def column_lf():
    return pl.LazyFrame({"col": pl.Series([1, 2, 3, 4], dtype=int)})


@pytest.fixture
def lf():
    return pl.LazyFrame(
        {
            "col_1": pl.Series([1, 2, 3, 4], dtype=int),
            "col_2": pl.Series([1, 2, 3, 4], dtype=int),
        }
    )


def _column_check_fn_df_out(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(data.key).ge(0))


def _column_check_fn_scalar_out(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(data.key).ge(0).all())


@pytest.mark.parametrize(
    "check_fn, invalid_data, expected_output, ignore_na",
    [
        pytest.param(
            _column_check_fn_df_out,
            [-1, 2, 3, -2],
            [False, True, True, False],
            False,
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Polars-style check functions receive PolarsData but narwhals backend passes different type",
                strict=True,
            ),
        ),
        [_column_check_fn_scalar_out, [-1, 2, 3, -2], [False], False],
        pytest.param(
            _column_check_fn_df_out,
            [-1, 2, 3, None],
            [False, True, True, True],
            True,
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Polars-style check functions receive PolarsData but narwhals backend passes different type",
                strict=True,
            ),
        ),
        [_column_check_fn_scalar_out, [-1, 2, 3, None], [False], True],
        pytest.param(
            _column_check_fn_df_out,
            [-1, 2, 3, None],
            [False, True, True, False],
            False,
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Polars-style check functions receive PolarsData but narwhals backend passes different type",
                strict=True,
            ),
        ),
    ],
)
def test_polars_column_check(
    column_lf,
    check_fn,
    invalid_data,
    expected_output,
    ignore_na,
):
    check = pa.Check(check_fn, ignore_na=ignore_na)
    check_result = check(column_lf, column="col")
    assert check_result.check_passed.collect().item()

    invalid_lf = column_lf.with_columns(col=pl.Series(invalid_data, dtype=int))
    invalid_check_result = check(invalid_lf, column="col")
    assert not invalid_check_result.check_passed.collect().item()
    assert (
        invalid_check_result.check_output.collect()[CHECK_OUTPUT_KEY].to_list()
        == expected_output
    )


def test_polars_check_ignore_na_false_fails_null_rows():
    """A null value fails the check when ignore_na=False.

    Regression test: the narwhals backend used to discard null check outputs
    (``all()``/``filter(~...)`` both drop nulls), which made ``ignore_na=False``
    inert. Null outputs are now filled with False so the null row is reported
    as a failure, matching the native polars backend.
    """
    lf = pl.LazyFrame({"col": pl.Series([None, 1, 2], dtype=int)})
    schema = pa.DataFrameSchema(
        {"col": pa.Column(int, pa.Check.ge(0, ignore_na=False), nullable=True)}
    )

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(lf)

    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        schema.validate(lf, lazy=True)
    assert exc_info.value.failure_cases["failure_case"].to_list() == [None]


def _df_check_fn_df_out(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col("*").ge(0))


def _df_check_fn_col_out(data: pa.PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col("col_1").ge(pl.col("col_2")))


def _df_check_fn_scalar_out(data: pa.PolarsData):
    return data.lazyframe.select(pl.col("*").ge(0).all()).select(
        pl.all_horizontal("*")
    )


@pytest.mark.parametrize(
    "check_fn, invalid_data, expected_output",
    [
        pytest.param(
            _df_check_fn_df_out,
            {
                "col_1": pl.Series([-1, 2, -3, 4]),
                "col_2": pl.Series([1, 2, 3, -4]),
            },
            [False, True, False, False],
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Polars-style check functions receive PolarsData but narwhals backend passes different type",
                strict=True,
            ),
        ),
        pytest.param(
            _df_check_fn_col_out,
            {
                "col_1": pl.Series([1, 2, 3, 4]),
                "col_2": pl.Series([2, 1, 2, 5]),
            },
            [False, True, True, False],
            marks=pytest.mark.xfail(
                condition=CONFIG.use_narwhals_backend,
                reason="Polars-style check functions receive PolarsData but narwhals backend passes different type",
                strict=True,
            ),
        ),
        [
            _df_check_fn_scalar_out,
            {
                "col_1": pl.Series([-1, 2, 3, 4]),
                "col_2": pl.Series([2, 1, 2, 5]),
            },
            [False],
        ],
    ],
)
def test_polars_dataframe_check(
    lf,
    check_fn,
    invalid_data,
    expected_output,
):
    check = pa.Check(check_fn)
    check_result = check(lf, column=r"^col_\d+$")
    assert check_result.check_passed.collect().item()

    invalid_lf = lf.with_columns(**invalid_data)
    invalid_check_result = check(invalid_lf)
    assert not invalid_check_result.check_passed.collect().item()
    assert (
        invalid_check_result.check_output.collect()[CHECK_OUTPUT_KEY].to_list()
        == expected_output
    )


def _element_wise_check_fn(x):
    return x > 0


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Element-wise column check returns DataFrame not LazyFrame in Narwhals backend",
    strict=True,
)
def test_polars_element_wise_column_check(column_lf):
    check = pa.Check(_element_wise_check_fn, element_wise=True)
    col_schema = pa.Column(int, name="col", checks=check)
    validated_data = col_schema.validate(column_lf)
    assert validated_data.collect().equals(column_lf.collect())

    invalid_lf = column_lf.with_columns(
        col=pl.Series([-1, 2, 3, -2], dtype=int)
    )
    try:
        col_schema.validate(invalid_lf)
    except pa.errors.SchemaError as exc:
        exc.failure_cases.equals(pl.DataFrame({"col": [-1, -2]}))


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Element-wise checks produce DuplicateError in Narwhals backend",
    strict=True,
)
def test_polars_element_wise_dataframe_check(lf):
    check = pa.Check(_element_wise_check_fn, element_wise=True)
    schema = pa.DataFrameSchema(dtype=int, checks=check)
    validated_data = schema.validate(lf)
    assert validated_data.collect().equals(lf.collect())

    for col in lf.collect_schema():
        invalid_lf = lf.with_columns(**{col: pl.Series([-1, 2, -4, 3])})
        try:
            schema.validate(invalid_lf)
        except pa.errors.SchemaError as exc:
            exc.failure_cases.equals(pl.DataFrame({col: [-1, -4]}))


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Element-wise checks produce DuplicateError in Narwhals backend",
    strict=True,
)
def test_polars_element_wise_dataframe_different_dtypes(column_lf):
    # Custom check function
    def check_gt_2(v: int) -> bool:
        return v > 2

    def check_len_ge_2(v: str) -> bool:
        return len(v) >= 2

    lf = column_lf.with_columns(
        str_col=pl.Series(["aaa", "bb", "c", "dd"], dtype=str)
    )

    schema = pa.DataFrameSchema(
        {
            "col": pa.Column(
                dtype=int, checks=pa.Check(check_gt_2, element_wise=True)
            ),
            "str_col": pa.Column(
                dtype=str, checks=pa.Check(check_len_ge_2, element_wise=True)
            ),
        }
    )

    try:
        schema.validate(lf, lazy=True)
    except pa.errors.SchemaErrors as exc:
        assert exc.failure_cases["failure_case"].to_list() == ["1", "2", "c"]


def test_polars_custom_check():
    """Test that custom checks with more complex expressions are supported."""

    lf = pl.LazyFrame(
        {"column1": [None, "x", "y"], "column2": ["a", None, "c"]}
    )

    def custom_check(data: pa.PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(
            pl.when(
                pl.col("column1").is_null(),
                pl.col(data.key).is_null(),
            )
            .then(False)
            .otherwise(True)
        )

    schema = pa.DataFrameSchema(
        {
            "column1": pa.Column(str, nullable=True),
            "column2": pa.Column(
                str, nullable=True, checks=pa.Check(custom_check)
            ),
        }
    )

    validated_lf = schema.validate(lf)
    assert isinstance(validated_lf, pl.LazyFrame)

    invalid_lf = pl.LazyFrame(
        {"column1": [None, "x", "y"], "column2": [None, None, "c"]}
    )

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(invalid_lf)


def test_polars_column_check_n_failure_cases(column_lf):
    n_failure_cases = 2
    check = pa.Check(
        lambda data: data.lazyframe.select(pl.col("*").lt(0)),
        n_failure_cases=n_failure_cases,
    )
    schema = pa.DataFrameSchema({"col": pa.Column(checks=check)})

    try:
        schema.validate(column_lf, lazy=True)
    except pa.errors.SchemaErrors as exc:
        assert exc.failure_cases.shape[0] == n_failure_cases


def test_polars_dataframe_check_n_failure_cases(lf):
    n_failure_cases = 2
    check = pa.Check(
        lambda data: data.lazyframe.select(pl.col("*").lt(0)),
        n_failure_cases=n_failure_cases,
    )
    schema = pa.DataFrameSchema(checks=check)

    try:
        schema.validate(lf, lazy=True)
    except pa.errors.SchemaErrors as exc:
        assert exc.failure_cases.shape[0] == n_failure_cases


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Custom check signature incompatible with Narwhals backend",
    strict=True,
)
@pytest.mark.parametrize(
    "label, column, dtype, expected_substr",
    [
        (
            "List[str]",
            pl.Series([["gold", "magenta"], ["green"]]),
            pl.List(pl.String),
            '"magenta"',
        ),
        (
            "Array[int, 2]",
            pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2)),
            pl.Array(pl.Int64, 2),
            "[1,2]",
        ),
        (
            "Struct",
            pl.Series([{"x": 1}, {"x": 2}]),
            pl.Struct({"x": pl.Int64}),
            '"x"',
        ),
        (
            "List[Struct]",
            pl.Series([[{"a": 1}], [{"a": 2}]]),
            pl.List(pl.Struct({"a": pl.Int64})),
            '"a"',
        ),
        (
            "List[List[int]]",
            pl.Series([[[1, 2]], [[3, 4]]]),
            pl.List(pl.List(pl.Int64)),
            "[[1,2]]",
        ),
        (
            "Struct[List]",
            pl.Series(
                [{"items": [1, 2]}, {"items": [3]}],
                dtype=pl.Struct({"items": pl.List(pl.Int64)}),
            ),
            pl.Struct({"items": pl.List(pl.Int64)}),
            '"items"',
        ),
        (
            "Array[Struct, 2]",
            pl.Series(
                [[{"a": 1}, {"a": 2}], [{"a": 3}, {"a": 4}]],
                dtype=pl.Array(pl.Struct({"a": pl.Int64}), 2),
            ),
            pl.Array(pl.Struct({"a": pl.Int64}), 2),
            '"a"',
        ),
        (
            "List[Date]",
            pl.Series(
                [[dt.date(2026, 1, 1)], [dt.date(2026, 2, 2)]],
                dtype=pl.List(pl.Date),
            ),
            pl.List(pl.Date),
            "2026",
        ),
    ],
)
def test_polars_lazy_failure_cases_nested_column(
    label, column, dtype, expected_substr
):
    """Regression: lazy=True must not crash when a column-level check
    fails on a nested-dtype column (List, Array, Struct, and their
    nestings). The failure-case formatter previously cast the offending
    column to Utf8 directly, which Polars rejects for nested dtypes."""
    del label

    df = pl.DataFrame({"id": ["a", "b"], "nested": column})

    class S(pa.DataFrameModel):
        id: str
        nested: dtype  # type: ignore[valid-type]

        @pa.check("nested", name="always_fail")
        @classmethod
        def always_fail(cls, data: pa.PolarsData) -> pl.LazyFrame:
            return data.lazyframe.select(pl.lit(False).alias(data.key))

    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        S.validate(df, lazy=True)

    failure_cases = exc_info.value.failure_cases
    assert failure_cases.shape[0] >= 1
    assert "nested" in failure_cases["column"].to_list()
    rendered = failure_cases["failure_case"].to_list()
    assert any(expected_substr in str(v) for v in rendered)


@pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend,
    reason="Custom check signature incompatible with Narwhals backend",
    strict=True,
)
def test_polars_lazy_failure_cases_empty_and_null_list():
    """Pin behaviour for empty lists and nulls inside lists in the
    failure-case formatter."""

    df = pl.DataFrame(
        {
            "id": ["a", "b", "c"],
            "vals": pl.Series(
                [[], [1, None, 2], [3]], dtype=pl.List(pl.Int64)
            ),
        }
    )

    class S(pa.DataFrameModel):
        id: str
        vals: pl.List = pa.Field(dtype_kwargs={"inner": pl.Int64})

        @pa.check("vals", name="always_fail")
        @classmethod
        def always_fail(cls, data: pa.PolarsData) -> pl.LazyFrame:
            return data.lazyframe.select(
                pl.col(data.key).is_null().alias(data.key)
            )

    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        S.validate(df, lazy=True)

    rendered = exc_info.value.failure_cases["failure_case"].to_list()
    assert "[]" in rendered
    assert any("null" in str(v) for v in rendered)


_NARWHALS_MIXED_DTYPE_XFAIL = pytest.mark.xfail(
    condition=CONFIG.use_narwhals_backend
    and int(pl.__version__.split(".")[0]) >= 2,
    reason=(
        "Narwhals backend isin/notin builtin checks have no column dtype "
        "context to cast mixed numeric operands (polars 2.x)"
    ),
    strict=True,
)


@pytest.mark.parametrize(
    "column_dtype, allowed_values, data, passes",
    [
        # Floats checked against integer allowed values (polars 2.0).
        pytest.param(
            pl.Float64,
            [1, 2],
            [1.0, 2.0],
            True,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        pytest.param(
            pl.Float64,
            [1, 2],
            [1.0, 3.0],
            False,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        pytest.param(
            pl.Float32,
            [1, 2],
            [1.0, 2.0],
            True,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        # Integers checked against float allowed values.
        pytest.param(
            pl.Int64,
            [1.0, 2.0],
            [1, 2],
            True,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        pytest.param(
            pl.UInt32,
            [1.0, 2.0],
            [1, 3],
            False,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        # Fractional allowed values must not be truncated to match ints.
        pytest.param(
            pl.Int64,
            [1.5, 2.5],
            [1, 2],
            False,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        # Same-dtype controls.
        (pl.Float64, [1.0, 2.0], [1.0, 2.0], True),
        (pl.Int64, [1, 2], [1, 2], True),
    ],
)
def test_polars_isin_mixed_numeric_dtypes(
    column_dtype, allowed_values, data, passes
):
    """Regression test: ``Check.isin`` must not raise for mixed numeric
    column/value dtypes with polars 2.x (which removed the implicit
    integer-to-float coercion in ``is_in``)."""
    schema = pa.DataFrameSchema(
        {"a": pa.Column(column_dtype, checks=pa.Check.isin(allowed_values))}
    )
    df = pl.DataFrame({"a": pl.Series(data, dtype=column_dtype)})

    if passes:
        validated = schema.validate(df)
        assert validated.get_column("a").to_list() == data
    else:
        with pytest.raises(pa.errors.SchemaError) as exc_info:
            schema.validate(df)
        # An ``is_in`` dtype crash must not masquerade as an expected
        # schema failure (the narwhals backend raises it on polars 2.x).
        assert "InvalidOperationError" not in str(exc_info.value)


@pytest.mark.parametrize(
    "column_dtype, forbidden_values, data, passes",
    [
        # Floats checked against integer forbidden values (polars 2.0).
        pytest.param(
            pl.Float64,
            [1, 2],
            [1.0, 3.0],
            False,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        pytest.param(
            pl.Float64,
            [1, 2],
            [3.0, 4.0],
            True,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        # Integers checked against float forbidden values.
        pytest.param(
            pl.Int64,
            [1.0, 2.0],
            [1, 3],
            False,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        pytest.param(
            pl.UInt32,
            [1.0, 2.0],
            [3, 4],
            True,
            marks=_NARWHALS_MIXED_DTYPE_XFAIL,
        ),
        # Same-dtype controls.
        (pl.Float64, [1.0, 2.0], [3.0, 4.0], True),
        (pl.Int64, [1, 2], [3, 4], True),
    ],
)
def test_polars_notin_mixed_numeric_dtypes(
    column_dtype, forbidden_values, data, passes
):
    """Regression test: ``Check.notin`` shares the ``is_in`` dtype
    coercion issue with polars 2.x."""
    schema = pa.DataFrameSchema(
        {"a": pa.Column(column_dtype, checks=pa.Check.notin(forbidden_values))}
    )
    df = pl.DataFrame({"a": pl.Series(data, dtype=column_dtype)})

    if passes:
        validated = schema.validate(df)
        assert validated.get_column("a").to_list() == data
    else:
        with pytest.raises(pa.errors.SchemaError) as exc_info:
            schema.validate(df)
        # An ``is_in`` dtype crash must not masquerade as an expected
        # schema failure (the narwhals backend raises it on polars 2.x).
        assert "InvalidOperationError" not in str(exc_info.value)


@pytest.mark.parametrize(
    "check",
    [
        pa.Check.str_length(2, 3),
        pa.Check.str_contains("a"),
        pa.Check.str_matches("^a"),
        pa.Check.str_startswith("a"),
        pa.Check.str_endswith("a"),
    ],
    ids=[
        "str_length",
        "str_contains",
        "str_matches",
        "str_startswith",
        "str_endswith",
    ],
)
def test_polars_string_checks_on_all_null_column(check):
    """A column of only nulls has the ``Null`` dtype, which the string
    namespace rejects with "invalid series dtype: expected String, got null".
    Every value in the column is null, so a nullable column should validate,
    as it does on the pandas and pyarrow backends."""
    schema = pa.DataFrameSchema({"a": pa.Column(nullable=True, checks=check)})
    df = pl.DataFrame({"a": [None]})

    validated = schema.validate(df)
    assert validated.get_column("a").to_list() == [None]


@pytest.mark.parametrize(
    "check",
    [
        pa.Check.str_length(2, 3),
        pa.Check.str_contains("1"),
        pa.Check.str_matches("^1"),
        pa.Check.str_startswith("1"),
        pa.Check.str_endswith("0"),
    ],
    ids=[
        "str_length",
        "str_contains",
        "str_matches",
        "str_startswith",
        "str_endswith",
    ],
)
def test_polars_string_checks_reject_non_string_column(check):
    """An unknown-dtype column is cast to ``String`` so an all-null column can
    be validated. A column holding values of another dtype must not be coerced
    by that cast: every value here would satisfy the check if ``10`` were read
    as ``"10"``, so the check has to fail on the integer dtype instead."""
    schema = pa.DataFrameSchema({"a": pa.Column(nullable=True, checks=check)})
    df = pl.DataFrame({"a": [10]})

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df)


def test_polars_non_string_check_on_all_null_column():
    """Only the string checks need the cast to ``String``. Every other check
    has to see the column as it is: a string-cast column can no longer be
    compared with a number, which would turn a passing comparison against
    nulls into an error."""
    schema = pa.DataFrameSchema(
        {"a": pa.Column(nullable=True, checks=pa.Check.equal_to(5))}
    )
    df = pl.DataFrame({"a": [None]})

    validated = schema.validate(df)
    assert validated.get_column("a").to_list() == [None]
