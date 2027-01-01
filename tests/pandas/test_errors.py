"""Test pickling behavior of SchemaError and SchemaErrors.

See issue #713:
In a multiprocessing or concurrent.futures.ProcessPoolExecutor
situation if a subprocess does not handle the SchemaError itself, it is pickled
and piped back to the main process. This requires picklability, and limits the
pickled size to 2 GiB.
The Exception contains full data and schema. Most Check objects are not picklable.
DataFrames may be large. The signature of SchemaError needs special unpickling
behavior.
"""

import multiprocessing
import pickle
from typing import NoReturn, cast

import numpy as np
import pandas as pd
import pytest

from pandera.backends.pandas.error_formatters import (
    describe_dtype_mismatch,
    format_vectorized_error_message,
    reshape_failure_cases,
)
from pandera.config import ValidationDepth, config_context
from pandera.engines import numpy_engine, pandas_engine
from pandera.errors import (
    ParserError,
    ReducedPickleExceptionBase,
    SchemaError,
    SchemaErrors,
)
from pandera.pandas import (
    Category,
    Check,
    Column,
    DataFrameSchema,
    SeriesSchema,
)


class MyError(ReducedPickleExceptionBase):
    """Generic implementation of `ReducedPickleExceptionBase`."""

    TO_STRING_KEYS = ["foo_a", "foo_c"]

    def __init__(self, foo_a, msg, foo_b):
        super().__init__(msg)
        self.foo_a = foo_a
        self.foo_b = foo_b
        self.foo_c = 1337


@pytest.fixture(name="reduced_pickle_exception")
def fixture_reduced_pickle_exception() -> MyError:
    """Fixture for MyError instance."""
    return MyError(
        foo_a=lambda x: x + 1,
        msg="error message",
        foo_b=42,
    )


class TestReducedPickleException:
    """Test pickling behavior of `ReducedPickleExceptionBase`.

    Uses `MyError` implementation.
    """

    @staticmethod
    def test_pickle(reduced_pickle_exception: MyError) -> None:
        """Simple test for non-empty pickled object"""
        pickled = pickle.dumps(reduced_pickle_exception)
        assert pickled

    def test_unpickle(self, reduced_pickle_exception: MyError) -> None:
        """Test for expected unpickling behavior.

        Expects a warning.
        """
        pickled = pickle.dumps(reduced_pickle_exception)
        with pytest.warns(
            UserWarning,
            match="Pickling MyError does not preserve state: Attributes "
            r"\['foo_a', 'foo_c'\] become string representations.",
        ):
            unpickled = cast(MyError, pickle.loads(pickled))
        self.validate_unpickled(unpickled)

    @staticmethod
    def validate_unpickled(exc_unpickled: MyError) -> None:
        """Validate unpickled exception."""
        assert str(exc_unpickled) == "error message"
        assert isinstance(exc_unpickled.foo_a, str)
        assert "<locals>.<lambda>" in exc_unpickled.foo_a
        assert exc_unpickled.foo_b == 42
        assert exc_unpickled.foo_c == "1337"

    @staticmethod
    def raise_my_error() -> NoReturn:
        """Throw MyError instance.

        Intended for subprocesses.
        """
        raise MyError(
            foo_a=lambda x: x + 1,
            msg="error message",
            foo_b=42,
        )

    def test_subprocess(self):
        """Test exception propagation from subprocess."""
        with multiprocessing.Pool(1) as pool:
            try:
                with pytest.warns(
                    UserWarning,
                    match="Pickling MyError does not preserve state: Attributes "
                    r"\['foo_a', 'foo_c'\] become string representations.",
                ):
                    pool.apply(self.raise_my_error, args=())
            except MyError as exc:
                self.validate_unpickled(exc)
            else:
                pytest.fail("MyError not raised")


@pytest.fixture(name="int_dataframe")
def fixture_int_dataframe() -> pd.DataFrame:
    """Fixture for simple DataFrame with one negative value."""
    return pd.DataFrame({"a": [-1, 0, 1]})


def _multi_check_schema() -> DataFrameSchema:
    """Schema with multiple positivity checks on column `a`"""
    return DataFrameSchema(
        {
            "a": Column(
                int,
                [
                    Check.isin([0, 1]),
                    Check(lambda x: x >= 0),
                ],
            ),
        }
    )


@pytest.fixture(name="multi_check_schema")
def fixture_multi_check_schema() -> DataFrameSchema:
    """Schema with multiple positivity checks on column `a`"""
    return _multi_check_schema()


@pytest.mark.filterwarnings("ignore:Pickling SchemaError")
class TestSchemaError:
    """Tests pickling behavior of errors.SchemaError."""

    @staticmethod
    @pytest.mark.parametrize(
        "check_obj", [Check.isin([0, 1]), Check(lambda x: x >= 0)]
    )
    def test_pickling(int_dataframe: pd.DataFrame, check_obj: Check):
        """Test for a non-empty pickled object."""
        schema = DataFrameSchema({"a": Column(int, check_obj)})
        try:
            # fails for element -1
            schema.validate(int_dataframe)
        except SchemaError as exc:
            # must be non-empty byte-array
            assert pickle.dumps(exc)
        else:
            pytest.fail("SchemaError not raised")

    @pytest.mark.parametrize("n_tile", [1, 10000])
    def test_unpickling(self, int_dataframe: pd.DataFrame, n_tile: int):
        """Tests content validity of unpickled SchemaError."""
        df = pd.DataFrame(
            {"a": np.tile(int_dataframe["a"].to_numpy(), n_tile)}
        )
        schema = DataFrameSchema({"a": Column(int, Check.isin([0, 1]))})
        loaded = None
        try:
            # fails for element -1
            schema.validate(df)
        except SchemaError as exc:
            loaded = cast(SchemaError, pickle.loads(pickle.dumps(exc)))
        else:
            pytest.fail("SchemaError not raised")
        assert loaded is not None
        self._validate_error(df, n_tile, loaded)

    @staticmethod
    def _validate_error(df: pd.DataFrame, n_tile: int, exc: SchemaError):
        """General validation of Exception content."""
        assert exc is not None
        assert (
            "Column 'a' failed element-wise validator number 0: isin([0, 1]) failure cases: -1"
            in str(exc)
        )
        assert exc.schema == "<Schema Column(name=a, type=DataType(int64))>"
        assert exc.data == str(df)
        # `failure_cases` is limited to 10 by `n_failure_cases` of `Check`
        assert exc.failure_cases == str(
            pd.DataFrame(
                {
                    "index": np.arange(n_tile) * 3,
                    "failure_case": np.full(n_tile, fill_value=-1, dtype=int),
                }
            )
        )
        assert exc.check == "<Check isin: isin([0, 1])>"
        assert exc.check_index == 0
        assert exc.check_output == str(
            pd.Series(np.tile([False, True, True], n_tile), name="a")
        )


@pytest.mark.filterwarnings("ignore:Pickling SchemaError")
class TestSchemaErrors:
    """Tests pickling behavior of errors.SchemaErrors."""

    @staticmethod
    @pytest.mark.parametrize(
        "schema",
        [
            DataFrameSchema(
                {
                    "a": Column(
                        int,
                        [
                            Check.isin([0, 1]),
                            Check(lambda x: x >= 0),
                        ],
                    ),
                }
            ),
            DataFrameSchema(
                {
                    "a": Column(int, Check.isin([0, 1])),
                }
            ),
        ],
    )
    def test_pickling(int_dataframe: pd.DataFrame, schema: DataFrameSchema):
        """Test for a non-empty pickled object."""
        try:
            schema.validate(int_dataframe, lazy=True)
        except SchemaErrors as exc:
            # expect non-empty bytes
            assert pickle.dumps(exc)
        else:
            pytest.fail("SchemaErrors not raised")

    def test_unpickling(
        self, int_dataframe: pd.DataFrame, multi_check_schema: DataFrameSchema
    ):
        """Tests content validity of unpickled SchemaErrors."""
        try:
            multi_check_schema.validate(int_dataframe, lazy=True)
        except SchemaErrors as exc:
            loaded = pickle.loads(pickle.dumps(exc))
            assert loaded is not None
            self._compare_exception_with_unpickled(exc, loaded)
        else:
            pytest.fail("SchemaErrors not raised")

    @staticmethod
    def _compare_exception_with_unpickled(
        exc_native: SchemaErrors, exc_unpickled: SchemaErrors
    ):
        """Compare content of native SchemaErrors with unpickled one."""
        assert isinstance(exc_native, SchemaErrors)
        assert isinstance(exc_unpickled, SchemaErrors)
        # compare message
        assert str(exc_unpickled) == str(exc_native)
        # compare schema_errors as string, as it is a nested container with
        # elements that compare by identity
        assert str(exc_unpickled.schema_errors) == str(
            exc_native.schema_errors
        )
        assert exc_unpickled.error_counts == exc_native.error_counts
        assert exc_unpickled.failure_cases == str(exc_native.failure_cases)
        assert exc_unpickled.data == str(exc_native.data)

    @staticmethod
    def test_schema_property(int_dataframe: pd.DataFrame):
        """Test for schema property access."""
        schema = DataFrameSchema(
            name="int_isin",
            columns={
                "a": Column(int, Check.isin([0, 1])),
            },
        )
        try:
            schema.validate(int_dataframe, lazy=True)
        except SchemaErrors as exc:
            assert exc.schema.name == "int_isin"
        else:
            pytest.fail("SchemaErrors not raised")

    @staticmethod
    def test_message_contains_schema_name(int_dataframe: pd.DataFrame):
        """Test for schema property access."""
        schema_name = "int_isin"
        schema = DataFrameSchema(
            name=schema_name,
            columns={
                "a": Column(int, Check.isin([0, 1])),
            },
        )
        with pytest.raises(SchemaErrors) as e:
            schema.validate(int_dataframe, lazy=True)

        assert schema.name in str(e.value)


@pytest.mark.filterwarnings("ignore:Pickling ParserError")
def test_pickling_parser_error():
    """Test pickling behavior of ParserError."""
    try:
        pandas_engine.Engine.dtype(int).try_coerce(pd.Series(["a", 0, "b"]))
    except ParserError as exc:
        pickled = pickle.dumps(exc)
        # must be non-empty byte-array
        assert pickled
        unpickled = pickle.loads(pickled)
        assert str(unpickled) == str(exc)
        assert unpickled.failure_cases == str(exc.failure_cases)
    else:
        pytest.fail("ParserError not raised")


def test_unhashable_types_rendered_on_failing_checks_with_lazy_validation():
    """Make sure that SchemaErrors from unhashable values are up to specification.

    Regression test for https://github.com/unionai-oss/pandera/issues/1013
    """
    schema = DataFrameSchema({"x": Column(numpy_engine.Object, Check.eq(0))})
    unhashables = [set(), {}, []]

    with pytest.raises(SchemaErrors) as e:
        schema.validate(pd.DataFrame({"x": unhashables}), lazy=True)

    assert e.value.failure_cases.failure_case.to_list() == unhashables


@pytest.mark.parametrize(
    "as_dataframe", [False, True], ids=["series", "column"]
)
def test_failed_check_reports_row_labels(as_dataframe):
    """Repeated failing values can be located by their original row labels."""
    amounts = pd.Series(
        [1.0, -5.0, -5.0], index=["r01", "r02", "r04"], name="amount"
    )
    check = Check.gt(0)
    if as_dataframe:
        schema = DataFrameSchema({"amount": Column(float, check)})
        data = amounts.to_frame()
    else:
        schema = SeriesSchema(float, check, name="amount")
        data = amounts

    with pytest.raises(SchemaError) as exc:
        schema.validate(data)

    assert "failure cases: -5.0 (index='r02'), -5.0 (index='r04')" in str(
        exc.value
    )
    assert exc.value.failure_cases["index"].tolist() == ["r02", "r04"]


@pytest.mark.parametrize("label", [None, np.nan, pd.NaT])
@pytest.mark.parametrize("lazy", [False, True])
def test_failed_value_with_missing_row_label(label, lazy):
    """ignore_na applies to values, not their index labels."""
    data = pd.Series([-1.0, np.nan, 2.0], index=[label, "skip", "ok"])
    schema = SeriesSchema(float, Check.ge(0), nullable=True)

    with pytest.raises(SchemaErrors if lazy else SchemaError) as exc:
        schema.validate(data, lazy=lazy)

    failures = exc.value.failure_cases
    assert failures["failure_case"].tolist() == [-1.0]
    assert pd.isna(failures["index"].iloc[0])


@pytest.mark.parametrize("cellwise", [False, True])
def test_dataframe_check_with_missing_row_label(cellwise):
    data = pd.DataFrame({"qty": [-1, -2, 3]}, index=[np.nan, 1, 2])
    check = (
        Check(lambda df: df >= 0)
        if cellwise
        else Check(lambda df: df["qty"] >= 0)
    )
    schema = DataFrameSchema(checks=check)

    with pytest.raises(SchemaErrors) as exc:
        schema.validate(data, lazy=True)

    failures = exc.value.failure_cases
    missing = failures["index"].isna()
    assert failures.loc[missing, "failure_case"].tolist() == [
        {"qty": -1} if cellwise else -1
    ]
    assert failures.loc[~missing, "failure_case"].tolist() == [
        {"qty": -2} if cellwise else -2
    ]


def test_reshape_failure_cases_with_missing_row_label():
    data = pd.DataFrame({"a": [-1, np.nan], "b": [-2, -3]}, index=[np.nan, 7])
    result = reshape_failure_cases(data)
    assert result["column"].tolist() == ["a", "b", "b"]
    assert result["failure_case"].tolist() == [-1, -2, -3]
    assert result["index"].isna().tolist() == [True, True, False]
    assert result["index"].iloc[-1] == 7
    assert len(reshape_failure_cases(data, ignore_na=False)) == 4


def test_failure_message_without_row_labels():
    """Preformatted failure tables can report values without row labels."""
    failure_cases = pd.DataFrame(
        {"column": ["amount", "amount"], "failure_case": [-5.0, -6.0]}
    )
    check = Check.gt(0)
    column = Column(float, check, name="amount")

    message = format_vectorized_error_message(
        column, check, 0, reshape_failure_cases(failure_cases)
    )

    assert message == (
        "Column 'amount' failed element-wise validator number 0: "
        "greater_than(0) failure cases: -5.0, -6.0"
    )


@pytest.mark.parametrize(
    "validation_depth, expected_error",
    [
        (
            ValidationDepth.SCHEMA_AND_DATA,
            {
                "SCHEMA": {
                    "COLUMN_NOT_IN_SCHEMA": [
                        {
                            "schema": None,
                            "column": None,
                            "check": "column_in_schema",
                            "error": "column 'extra_column' not in DataFrameSchema {'id': <Schema Column(name=id, type=DataType(int64))>}",
                        }
                    ],
                    "SERIES_CONTAINS_NULLS": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "not_nullable",
                            "error": "non-nullable series 'id' contains null values:1   NaNName: id, dtype: float64",
                        }
                    ],
                    "WRONG_DATATYPE": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "dtype('int64')",
                            "error": "expected series 'id' to have type int64, got float64",
                        }
                    ],
                },
                "DATA": {
                    "DATAFRAME_CHECK": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "less_than(10)",
                            "error": "Column 'id' failed element-wise validator number 0: less_than(10) failure cases: 30.0 (index=2)",
                        }
                    ]
                },
            },
        ),
        (
            ValidationDepth.SCHEMA_ONLY,
            {
                "SCHEMA": {
                    "COLUMN_NOT_IN_SCHEMA": [
                        {
                            "schema": None,
                            "column": None,
                            "check": "column_in_schema",
                            "error": "column 'extra_column' not in DataFrameSchema {'id': <Schema Column(name=id, type=DataType(int64))>}",
                        }
                    ],
                    "SERIES_CONTAINS_NULLS": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "not_nullable",
                            "error": "non-nullable series 'id' contains null values:1   NaNName: id, dtype: float64",
                        }
                    ],
                    "WRONG_DATATYPE": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "dtype('int64')",
                            "error": "expected series 'id' to have type int64, got float64",
                        }
                    ],
                },
            },
        ),
        (
            ValidationDepth.DATA_ONLY,
            {
                "DATA": {
                    "DATAFRAME_CHECK": [
                        {
                            "schema": None,
                            "column": "id",
                            "check": "less_than(10)",
                            "error": "Column 'id' failed element-wise validator number 0: less_than(10) failure cases: 30.0 (index=2)",
                        }
                    ]
                }
            },
        ),
    ],
)
def test_validation_depth(validation_depth, expected_error):
    """Test the error report generated is relevant to the CONFIG.validation_depth"""
    with config_context(validation_depth=validation_depth):
        df = pd.DataFrame({"id": [1, None, 30], "extra_column": [1, 2, 3]})
        schema = DataFrameSchema(
            {"id": Column(int, Check.lt(10))}, strict=True
        )

        with pytest.raises(SchemaErrors) as e:
            schema.validate(df, lazy=True)

    assert e.value.message == expected_error


def test_category_dtype_error_reports_differing_categories():
    """A categorical dtype mismatch should report the differing categories.

    Both the expected and actual dtypes stringify to the bare word ``category``,
    so the message must surface the categories on each side (see issue #2051).
    """
    schema = DataFrameSchema({"status": Column(Category(["a", "b", "c"]))})
    df = pd.DataFrame(
        {
            "status": pd.Series(
                ["a", "b"], dtype=pd.CategoricalDtype(["a", "b"])
            )
        }
    )

    with pytest.raises(SchemaError) as exc:
        schema.validate(df)

    msg = str(exc.value)
    # The categories must appear on both sides, not the bare "category, got category".
    assert "to have type category, got category" not in msg
    assert "to have type category with categories ('a', 'b', 'c')" in msg
    assert "got category with categories ('a', 'b')" in msg


def test_category_dtype_error_reports_differing_ordered():
    """When only ``ordered`` differs, the message should surface it.

    The categories are identical, so without reporting ``ordered`` both sides
    of the message would be byte-for-byte identical and uninformative.
    """
    schema = DataFrameSchema(
        {"status": Column(Category(["a", "b"], ordered=True))}
    )
    df = pd.DataFrame(
        {
            "status": pd.Series(
                ["a", "b"],
                dtype=pd.CategoricalDtype(["a", "b"], ordered=False),
            )
        }
    )

    with pytest.raises(SchemaError) as exc:
        schema.validate(df)

    msg = str(exc.value)
    assert "ordered=True" in msg
    assert "ordered=False" in msg


def test_category_dtype_error_truncates_many_categories():
    """High-cardinality category lists are truncated to keep the message small."""
    expected = [f"c{i}" for i in range(50)]
    actual = [f"c{i}" for i in range(40)]
    schema = DataFrameSchema({"status": Column(Category(expected))})
    df = pd.DataFrame(
        {"status": pd.Series(actual, dtype=pd.CategoricalDtype(actual))}
    )

    with pytest.raises(SchemaError) as exc:
        schema.validate(df)

    msg = str(exc.value)
    # Counts are reported and the list is truncated rather than fully dumped.
    assert "category with 50 categories" in msg
    assert "category with 40 categories" in msg
    assert "+40 more" in msg
    assert "'c49'" not in msg and "'c39'" not in msg


def test_describe_dtype_mismatch_falls_back_without_categories():
    """Colliding dtype strings fall back to ``str()`` when categories are absent.

    ``Category()`` with no categories pinned stringifies to ``category`` but
    exposes ``categories=None``, so there is nothing to enrich the message with.
    """
    expected, actual = describe_dtype_mismatch(
        Category(["a", "b"]), Category()
    )
    assert (expected, actual) == ("category", "category")
