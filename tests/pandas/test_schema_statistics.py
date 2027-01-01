# pylint: disable=W0212
"""Unit tests for inferring statistics of pandas objects."""

import numpy as np
import pandas as pd
import pytest

import pandera.pandas as pa
import pandera.schema_statistics.pandas as schema_statistics
from pandera import dtypes
from pandera.engines import pandas_engine

DEFAULT_FLOAT = pandas_engine.Engine.dtype(float)
DEFAULT_INT = pandas_engine.Engine.dtype(int)

NUMERIC_TYPES = [
    pa.Int(),
    pa.UInt(),
    pa.Float(),
    pa.Complex(),
    pandas_engine.Engine.dtype("Int32"),
    pandas_engine.Engine.dtype("UInt32"),
]
INTEGER_TYPES = [
    dtypes.Int(),
    dtypes.Int8(),
    dtypes.Int16(),
    dtypes.Int32(),
    dtypes.Int64(),
    dtypes.UInt8(),
    dtypes.UInt16(),
    dtypes.UInt32(),
    dtypes.UInt64(),
]


def _create_dataframe(
    multi_index: bool = False, nullable: bool = False
) -> pd.DataFrame:
    if multi_index:
        index = pd.MultiIndex.from_arrays(
            [[1, 1, 2], ["a", "b", "c"]],
            names=["int_index", "str_index"],
        )
    else:
        index = pd.Index([10, 11, 12], name="int_index")  # type: ignore

    if nullable:
        if pa.pandas_version().release >= (3, 0, 0):
            # pandas 3.0 doesn't allow setting None in boolean columns directly
            # Create DataFrame with nullable types from the start
            df = pd.DataFrame(
                data={
                    "int": pd.array([None, 2, 3], dtype="Int64"),
                    "float": [None, 2.0, 3.0],
                    "boolean": pd.array([None, False, True], dtype="boolean"),
                    "string": [None, "b", "c"],
                    "datetime": pd.to_datetime([None, "20180102", "20180103"]),
                },
                index=index,
            )
        else:
            # pandas < 3.0: nullable ints become floats, booleans become objects
            df = pd.DataFrame(
                data={
                    "int": [1, 2, 3],
                    "float": [1.0, 2.0, 3.0],
                    "boolean": [True, False, True],
                    "string": ["a", "b", "c"],
                    "datetime": pd.to_datetime(
                        ["20180101", "20180102", "20180103"]
                    ),
                },
                index=index,
            )
            df.iloc[0] = None
    else:
        df = pd.DataFrame(
            data={
                "int": [1, 2, 3],
                "float": [1.0, 2.0, 3.0],
                "boolean": [True, False, True],
                "string": ["a", "b", "c"],
                "datetime": pd.to_datetime(
                    ["20180101", "20180102", "20180103"]
                ),
            },
            index=index,
        )

    return df


@pytest.mark.parametrize(
    "multi_index, nullable",
    [
        [False, False],
        [True, False],
        [False, True],
        [True, True],
    ],
)
def test_infer_dataframe_statistics(multi_index: bool, nullable: bool) -> None:
    """Test dataframe statistics are correctly inferred."""
    dataframe = _create_dataframe(multi_index, nullable)
    statistics = schema_statistics.infer_dataframe_statistics(dataframe)
    stat_columns = statistics["columns"]

    if pa.pandas_version().release >= (3, 0, 0):
        # pandas 3.0 uses nullable Int64 for nullable integers
        if nullable:
            int64_dtype = pandas_engine.Engine.dtype("Int64")
            assert int64_dtype.check(stat_columns["int"]["dtype"])
        else:
            assert DEFAULT_INT.check(stat_columns["int"]["dtype"])
    elif pa.pandas_version().release >= (1, 3, 0):
        if nullable:
            assert DEFAULT_FLOAT.check(stat_columns["int"]["dtype"])
        else:
            assert DEFAULT_INT.check(stat_columns["int"]["dtype"])
    else:
        if nullable:
            assert DEFAULT_FLOAT.check(stat_columns["boolean"]["dtype"])
        else:
            assert pandas_engine.Engine.dtype(bool).check(
                stat_columns["boolean"]["dtype"]
            )

    assert DEFAULT_FLOAT.check(stat_columns["float"]["dtype"])
    assert pandas_engine.Engine.dtype(str).check(
        stat_columns["string"]["dtype"]
    )
    assert pandas_engine.Engine.dtype(pa.DateTime).check(
        stat_columns["datetime"]["dtype"]
    )

    if multi_index:
        stat_indices = statistics["index"]
        for stat_index, name, dtype in zip(
            stat_indices,
            ["int_index", "str_index"],
            [DEFAULT_INT, pandas_engine.Engine.dtype(str)],
        ):
            assert stat_index["name"] == name
            assert dtype.check(stat_index["dtype"])
            assert not stat_index["nullable"]
    else:
        stat_index = statistics["index"][0]
        assert stat_index["name"] == "int_index"
        assert stat_index["dtype"] == DEFAULT_INT
        assert not stat_index["nullable"]

    for properties in stat_columns.values():
        if nullable:
            assert properties["nullable"]
        else:
            assert not properties["nullable"]


@pytest.mark.parametrize(
    "check_stats, expectation",
    [
        [
            {"greater_than_or_equal_to": {"min_value": 1}},
            [pa.Check.greater_than_or_equal_to(1)],
        ],
        [
            {"less_than_or_equal_to": {"max_value": 10}},
            [pa.Check.less_than_or_equal_to(10)],
        ],
        [
            {"isin": {"allowed_values": ["a", "b", "c"]}},
            [pa.Check.isin(["a", "b", "c"])],
        ],
        [
            {
                "greater_than_or_equal_to": {"min_value": 1},
                "less_than_or_equal_to": {"max_value": 10},
            },
            [
                pa.Check.greater_than_or_equal_to(1),
                pa.Check.less_than_or_equal_to(10),
            ],
        ],
        [
            {"str_length": {"min_value": 1, "max_value": 5}},
            [pa.Check.str_length(1, 5)],
        ],
        [{}, None],
    ],
)
def test_parse_check_statistics(check_stats, expectation) -> None:
    """Test that Checks are correctly parsed from check statistics."""
    if expectation is None:
        expectation = []
    checks = schema_statistics.parse_check_statistics(check_stats)
    if checks is None:
        checks = []
    assert set(checks) == set(expectation)


def test_parse_check_statistics_restores_tuple_group_keys() -> None:
    """Test that group keys read back as lists are restored as tuples."""
    checks = schema_statistics.parse_check_statistics(
        {
            "greater_than_or_equal_to": {
                "min_value": 1,
                "options": {
                    "groupby": ["group_a", "group_b"],
                    "groups": [["x", 1], ["y", 2]],
                },
            }
        }
    )
    assert checks is not None
    assert checks[0].groups == [("x", 1), ("y", 2)]


def test_parse_check_statistics_does_not_mutate_input() -> None:
    """Parsing the same statistics twice must keep check options."""
    check_stats = {
        "greater_than_or_equal_to": {
            "min_value": 1,
            "options": {"title": "at least one"},
        }
    }
    first = schema_statistics.parse_check_statistics(check_stats)
    second = schema_statistics.parse_check_statistics(check_stats)
    assert first is not None and second is not None
    assert first[0].title == "at least one"
    assert second[0].title == "at least one"
    assert check_stats == {
        "greater_than_or_equal_to": {
            "min_value": 1,
            "options": {"title": "at least one"},
        }
    }


def test_parse_checks_does_not_mutate_check_statistics() -> None:
    """Serializing a check must not add "options" to its statistics."""
    check = pa.Check.greater_than_or_equal_to(1, title="at least one")
    first = schema_statistics.parse_checks([check])
    second = schema_statistics.parse_checks([check])
    assert first == second
    assert check.statistics == {"min_value": 1}


def _test_statistics(statistics, expectations):
    if not isinstance(statistics, list):
        statistics = [statistics]
    if not isinstance(expectations, list):
        expectations = [expectations]

    for stats, expectation in zip(statistics, expectations):
        stat_dtype = stats.pop("dtype")
        expectation_dtype = expectation.pop("dtype")

        assert stats == expectation
        assert expectation_dtype.check(stat_dtype)


@pytest.mark.parametrize(
    "series, expectation",
    [
        *[
            [
                pd.Series(
                    [1, 2, 3], dtype=str(pandas_engine.Engine.dtype(data_type))
                ),
                {
                    "dtype": pandas_engine.Engine.dtype(data_type),
                    "nullable": False,
                    "checks": {
                        "greater_than_or_equal_to": 1,
                        "less_than_or_equal_to": 3,
                    },
                    "name": None,
                },
            ]
            for data_type in NUMERIC_TYPES
        ],
        [
            pd.Series(["a", "b", "c", "a"], dtype="category"),
            {
                "dtype": pandas_engine.Engine.dtype(pa.Category),
                "nullable": False,
                "checks": {"isin": ["a", "b", "c"]},
                "name": None,
            },
        ],
        [
            pd.Series(["a", "b", "c", "a"], dtype="string", name="str_series"),
            {
                "dtype": pandas_engine.Engine.dtype("string"),
                "nullable": False,
                "checks": None,
                "name": "str_series",
            },
        ],
        [
            pd.Series(pd.to_datetime(["20180101", "20180102", "20180103"])),
            {
                "dtype": pandas_engine.Engine.dtype(pa.DateTime),
                "nullable": False,
                "checks": {
                    "greater_than_or_equal_to": pd.Timestamp("20180101"),
                    "less_than_or_equal_to": pd.Timestamp("20180103"),
                },
                "name": None,
            },
        ],
    ],
)
def test_infer_series_schema_statistics(series, expectation) -> None:
    """Test series statistics are correctly inferred."""
    statistics = schema_statistics.infer_series_statistics(series)
    _test_statistics(statistics, expectation)


def test_infer_series_statistics_str_length_opt_in() -> None:
    """``infer_str_length=True`` adds str_length checks for string values;
    the default leaves string columns check-free so that inferred schemas
    keep validating after a column's dtype is updated (issue #2047)."""
    series = pd.Series(["a", "bcd", "ef"], name="str_series")

    default_stats = schema_statistics.infer_series_statistics(series)
    assert default_stats["checks"] is None

    stats = schema_statistics.infer_series_statistics(
        series, infer_str_length=True
    )
    assert stats["checks"] == {"str_length": {"min_value": 1, "max_value": 3}}


def test_infer_dataframe_statistics_str_length_opt_in() -> None:
    """``infer_str_length=True`` applies to string columns of a dataframe."""
    df = pd.DataFrame({"s": ["a", "bcd"], "n": [1, 2]})

    default_stats = schema_statistics.infer_dataframe_statistics(df)
    assert default_stats["columns"]["s"]["checks"] is None

    stats = schema_statistics.infer_dataframe_statistics(
        df, infer_str_length=True
    )
    assert stats["columns"]["s"]["checks"] == {
        "str_length": {"min_value": 1, "max_value": 3}
    }
    # numeric columns are unaffected by the flag
    assert stats["columns"]["n"]["checks"] == {
        "greater_than_or_equal_to": 1.0,
        "less_than_or_equal_to": 2.0,
    }


@pytest.mark.parametrize(
    "null_index, series, expectation",
    [
        *[
            [
                0,
                pd.Series([1, 2, 3], dtype=str(data_type)),
                {
                    # introducing nans to integer arrays upcasts to float
                    "dtype": DEFAULT_FLOAT,
                    "nullable": True,
                    "checks": {
                        "greater_than_or_equal_to": 2,
                        "less_than_or_equal_to": 3,
                    },
                    "name": None,
                },
            ]
            for data_type in INTEGER_TYPES
        ],
        pytest.param(
            # introducing nans to bool arrays upcasts to object for pandas 1.3+
            # but pandas 3.0 doesn't allow setting None in bool arrays
            0,
            pd.Series([True, False, True, False]),
            {
                "dtype": pandas_engine.Engine.dtype(pa.Object),
                "nullable": True,
                "checks": None,
                "name": None,
            },
            marks=pytest.mark.skipif(
                pa.pandas_version().release >= (3, 0, 0),
                reason="pandas 3.0 doesn't allow setting None in bool arrays",
            ),
        ),
        [
            0,
            pd.Series(["a", "b", "c", "a"], dtype="category"),
            {
                "dtype": pandas_engine.Engine.dtype(pa.Category),
                "nullable": True,
                "checks": {"isin": ["a", "b", "c"]},
                "name": None,
            },
        ],
        [
            0,
            pd.Series(["a", "b", "c", "a"], name="str_series"),
            {
                "dtype": pandas_engine.Engine.dtype(str),
                "nullable": True,
                "checks": None,
                "name": "str_series",
            },
        ],
        [
            2,
            pd.Series(pd.to_datetime(["20180101", "20180102", "20180103"])),
            {
                "dtype": pandas_engine.Engine.dtype(pa.DateTime),
                "nullable": True,
                "checks": {
                    "greater_than_or_equal_to": pd.Timestamp("20180101"),
                    "less_than_or_equal_to": pd.Timestamp("20180102"),
                },
                "name": None,
            },
        ],
    ],
)
def test_infer_nullable_series_schema_statistics(
    null_index, series, expectation
):
    """Test nullable series statistics are correctly inferred."""
    series.iloc[null_index] = None
    statistics = schema_statistics.infer_series_statistics(series)
    _test_statistics(statistics, expectation)


@pytest.mark.parametrize(
    "null_values, dtype",
    (
        ([pd.NaT, pd.NaT], pandas_engine.Engine.dtype(pa.DateTime)),
        ([np.nan, np.nan], DEFAULT_FLOAT),
        ([None, None], pandas_engine.Engine.dtype(pa.Object)),
        # Mixed 'null' types
        ([pd.NaT, np.nan], pandas_engine.Engine.dtype(pa.DateTime)),
        ([None, pd.NaT], pandas_engine.Engine.dtype(pa.DateTime)),
        ([None, np.nan], DEFAULT_FLOAT),
    ),
)
def test_empty_series_schema_statistics(null_values, dtype):
    """Test 'empty' series statistics are correctly inferred."""
    series = pd.Series(null_values)
    statistics = schema_statistics.infer_series_statistics(series)
    expectation = {
        "dtype": dtype,
        "nullable": True,
        "checks": None,
        "name": None,
    }
    _test_statistics(statistics, expectation)


@pytest.mark.parametrize(
    "index, expectation",
    [
        [
            pd.RangeIndex(20),
            [
                {
                    "name": None,
                    "dtype": DEFAULT_INT,
                    "nullable": False,
                    "checks": None,
                }
            ],
        ],
        [
            pd.Index([1, 2, 3], name="int_index"),
            [
                {
                    "name": "int_index",
                    "dtype": DEFAULT_INT,
                    "nullable": False,
                    "checks": None,
                }
            ],
        ],
        [
            pd.Index(["foo", "bar", "baz"], name="str_index"),
            [
                {
                    "name": "str_index",
                    # pandas 3.0 uses StringDtype for string indices
                    "dtype": (
                        pandas_engine.Engine.dtype(str)
                        if pa.pandas_version().release >= (3, 0, 0)
                        else pandas_engine.Engine.dtype("object")
                    ),
                    "nullable": False,
                    "checks": None,
                },
            ],
        ],
        [
            pd.MultiIndex.from_arrays(
                [[10, 11, 12], pd.Series(["a", "b", "c"], dtype="category")],
                names=["int_index", "str_index"],
            ),
            [
                {
                    "name": "int_index",
                    "dtype": DEFAULT_INT,
                    "nullable": False,
                    "checks": None,
                },
                {
                    "name": "str_index",
                    "dtype": pandas_engine.Engine.dtype(pa.Category),
                    "nullable": False,
                    "checks": None,
                },
            ],
        ],
        # UserWarning cases
        [1, UserWarning],
        ["foo", UserWarning],
        [{"foo": "bar"}, UserWarning],
        [["foo", "bar"], UserWarning],
        [pd.Series(["foo", "bar"]), UserWarning],
        [pd.DataFrame({"column": ["foo", "bar"]}), UserWarning],
    ],
)
def test_infer_index_statistics(index, expectation):
    """Test that index statistics are correctly inferred."""
    if expectation is UserWarning:
        with pytest.warns(UserWarning, match="^index type .+ not recognized"):
            schema_statistics.infer_index_statistics(index)
    else:
        _test_statistics(
            schema_statistics.infer_index_statistics(index), expectation
        )


def test_get_dataframe_schema_statistics():
    """Test that dataframe schema statistics logic is correct."""
    schema = pa.DataFrameSchema(
        columns={
            "int": pa.Column(
                int,
                checks=[
                    pa.Check.greater_than_or_equal_to(0),
                    pa.Check.less_than_or_equal_to(100),
                ],
                nullable=True,
                description="Integer column with title",
                title="integer_col",
            ),
            "float": pa.Column(
                float,
                checks=[
                    pa.Check.greater_than_or_equal_to(50),
                    pa.Check.less_than_or_equal_to(100),
                ],
                description="Float col no title",
            ),
            "str": pa.Column(
                str,
                checks=[pa.Check.isin(["foo", "bar", "baz"])],
            ),
        },
        index=pa.Index(
            int,
            checks=pa.Check.greater_than_or_equal_to(0),
            nullable=False,
            name="int_index",
        ),
    )
    expectation = {
        "checks": None,
        "columns": {
            "int": {
                "dtype": DEFAULT_INT,
                "checks": [
                    {
                        "min_value": 0,
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "greater_than_or_equal_to",
                        },
                    },
                    {
                        "max_value": 100,
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "less_than_or_equal_to",
                        },
                    },
                ],
                "nullable": True,
                "unique": False,
                "coerce": False,
                "required": True,
                "regex": False,
                "description": "Integer column with title",
                "title": "integer_col",
                "drop_invalid_rows": False,
            },
            "float": {
                "dtype": DEFAULT_FLOAT,
                "checks": [
                    {
                        "min_value": 50,
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "greater_than_or_equal_to",
                        },
                    },
                    {
                        "max_value": 100,
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "less_than_or_equal_to",
                        },
                    },
                ],
                "nullable": False,
                "unique": False,
                "coerce": False,
                "required": True,
                "regex": False,
                "description": "Float col no title",
                "title": None,
                "drop_invalid_rows": False,
            },
            "str": {
                "dtype": pandas_engine.Engine.dtype(str),
                "checks": [
                    {
                        "allowed_values": ["foo", "bar", "baz"],
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "isin",
                        },
                    }
                ],
                "nullable": False,
                "unique": False,
                "coerce": False,
                "required": True,
                "regex": False,
                "description": None,
                "title": None,
                "drop_invalid_rows": False,
            },
        },
        "index": [
            {
                "dtype": DEFAULT_INT,
                "checks": [
                    {
                        "min_value": 0,
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": "greater_than_or_equal_to",
                        },
                    }
                ],
                "nullable": False,
                "coerce": False,
                "name": "int_index",
                "unique": False,
                "description": None,
                "title": None,
                "drop_invalid_rows": False,
            }
        ],
        "coerce": False,
    }
    statistics = schema_statistics.get_dataframe_schema_statistics(schema)
    assert statistics == expectation


def test_get_dataframe_schema_statistics_preserves_column_default():
    schema = pa.DataFrameSchema(columns={"a": pa.Column(int, default=1)})

    statistics = schema_statistics.get_dataframe_schema_statistics(schema)

    assert statistics["columns"]["a"]["default"] == 1


def test_get_dataframe_schema_statistics_preserves_report_duplicates():
    schema = pa.DataFrameSchema(
        columns={
            "a": pa.Column(int, unique=True, report_duplicates="exclude_first")
        }
    )

    statistics = schema_statistics.get_dataframe_schema_statistics(schema)

    assert statistics["columns"]["a"]["report_duplicates"] == "exclude_first"


def test_get_dataframe_schema_statistics_omits_default_report_duplicates():
    schema = pa.DataFrameSchema(columns={"a": pa.Column(int, unique=True)})

    statistics = schema_statistics.get_dataframe_schema_statistics(schema)

    assert "report_duplicates" not in statistics["columns"]["a"]


def test_get_series_schema_statistics():
    """Test that series schema statistics logic is correct."""
    schema = pa.SeriesSchema(
        int,
        nullable=False,
        checks=[
            pa.Check.greater_than_or_equal_to(0),
            pa.Check.less_than_or_equal_to(100),
        ],
    )
    statistics = schema_statistics.get_series_schema_statistics(schema)
    assert statistics == {
        "dtype": pandas_engine.Engine.dtype(int),
        "nullable": False,
        "checks": [
            {
                "min_value": 0,
                "options": {
                    "ignore_na": True,
                    "raise_warning": False,
                    "check_name": "greater_than_or_equal_to",
                },
            },
            {
                "max_value": 100,
                "options": {
                    "ignore_na": True,
                    "raise_warning": False,
                    "check_name": "less_than_or_equal_to",
                },
            },
        ],
        "name": None,
        "coerce": False,
        "unique": False,
        "description": None,
        "title": None,
        "drop_invalid_rows": False,
    }


@pytest.mark.parametrize(
    "index_schema_component, expectation",
    [
        [
            pa.Index(
                int,
                checks=[
                    pa.Check.greater_than_or_equal_to(10),
                    pa.Check.less_than_or_equal_to(20),
                ],
                nullable=False,
                name="int_index",
            ),
            [
                {
                    "dtype": pandas_engine.Engine.dtype(int),
                    "nullable": False,
                    "checks": [
                        {
                            "min_value": 10,
                            "options": {
                                "ignore_na": True,
                                "raise_warning": False,
                                "check_name": "greater_than_or_equal_to",
                            },
                        },
                        {
                            "max_value": 20,
                            "options": {
                                "ignore_na": True,
                                "raise_warning": False,
                                "check_name": "less_than_or_equal_to",
                            },
                        },
                    ],
                    "name": "int_index",
                    "coerce": False,
                    "unique": False,
                    "description": None,
                    "title": None,
                    "drop_invalid_rows": False,
                }
            ],
        ]
    ],
)
def test_get_index_schema_statistics(index_schema_component, expectation):
    """Test that index schema statistics logic is correct."""
    statistics = schema_statistics.get_index_schema_statistics(
        index_schema_component
    )
    _test_statistics(statistics, expectation)


@pytest.mark.parametrize(
    "checks, expectation",
    [
        *[
            [
                [check],
                [
                    {
                        **(check.statistics or {}),
                        "options": {
                            "ignore_na": True,
                            "raise_warning": False,
                            "check_name": check.name,
                        },
                    }
                ],
            ]
            for check in [
                pa.Check.greater_than(1),
                pa.Check.less_than(1),
                pa.Check.in_range(1, 3),
                pa.Check.equal_to(1),
                pa.Check.not_equal_to(1),
                pa.Check.notin([1, 2, 3]),
                pa.Check.str_matches("foobar"),
                pa.Check.str_contains("foobar"),
                pa.Check.str_startswith("foobar"),
                pa.Check.str_endswith("foobar"),
                pa.Check.str_length(5, 10),
            ]
        ],
        # multiple checks at once
        [
            [
                pa.Check.greater_than_or_equal_to(10),
                pa.Check.less_than_or_equal_to(50),
                pa.Check.isin([10, 20, 30, 40, 50]),
            ],
            [
                {
                    "min_value": 10,
                    "options": {
                        "ignore_na": True,
                        "raise_warning": False,
                        "check_name": "greater_than_or_equal_to",
                    },
                },
                {
                    "max_value": 50,
                    "options": {
                        "ignore_na": True,
                        "raise_warning": False,
                        "check_name": "less_than_or_equal_to",
                    },
                },
                {
                    "allowed_values": [10, 20, 30, 40, 50],
                    "options": {
                        "ignore_na": True,
                        "raise_warning": False,
                        "check_name": "isin",
                    },
                },
            ],
        ],
    ],
)
def test_parse_checks_and_statistics_roundtrip(checks, expectation):
    """
    Test that parse checks correctly obtain statistics from checks and
    vice-versa.
    """
    if expectation is ValueError:
        with pytest.raises(ValueError):
            schema_statistics.parse_checks(checks)
        return
    assert schema_statistics.parse_checks(checks) == expectation

    check_statistics = {check.name: check.statistics for check in checks}
    check_list = schema_statistics.parse_check_statistics(check_statistics)
    assert all(
        c1.name == c2.name and c1.statistics == c2.statistics
        for c1, c2 in zip(
            sorted(checks, key=lambda x: x.name),
            sorted(check_list, key=lambda x: x.name),
        )
    )


# pylint: disable=unused-argument
def test_parse_checks_and_statistics_no_param(extra_registered_checks):
    """
    Ensure that an edge case where a check does not have parameters is
    appropriately handled.
    """

    checks = [pa.Check.no_param_check()]
    expectation = [
        {
            "options": {
                "check_name": "no_param_check",
                "ignore_na": True,
                "raise_warning": False,
            }
        }
    ]

    assert schema_statistics.parse_checks(checks) == expectation

    check_statistics = {check.name: check.statistics for check in checks}
    check_list = schema_statistics.parse_check_statistics(check_statistics)

    assert all(
        c1.name == c2.name and c1.statistics == c2.statistics
        for c1, c2 in zip(
            sorted(checks, key=lambda x: x.name),
            sorted(check_list, key=lambda x: x.name),
        )
    )


def test_parse_checks_custom_error_for_registered_custom_check(
    extra_registered_checks,
):
    """Ensure custom check errors are serialized for registered checks."""
    checks = [pa.Check.no_param_check(error="custom check error")]
    expectation = [
        {
            "options": {
                "check_name": "no_param_check",
                "ignore_na": True,
                "raise_warning": False,
                "error": "custom check error",
            }
        }
    ]

    assert schema_statistics.parse_checks(checks) == expectation


def test_parse_checks_invalid_builtin_stats_keeps_custom_error():
    """Ensure invalid built-in stats do not drop custom error messages."""
    check = pa.Check.greater_than(1, error="custom gt error")
    check.statistics = {"bad_key": 1}

    expectation = [
        {
            "bad_key": 1,
            "options": {
                "check_name": "greater_than",
                "ignore_na": True,
                "raise_warning": False,
                "error": "custom gt error",
            },
        }
    ]

    assert schema_statistics.parse_checks([check]) == expectation


def test_parse_checks_named_builtin_keeps_registered_name():
    """A user-supplied ``name`` must not hide a built-in check."""
    check = pa.Check.greater_than(1, name="positive")
    expectation = [
        {
            "min_value": 1,
            "options": {
                "check_name": "greater_than",
                "ignore_na": True,
                "raise_warning": False,
                "name": "positive",
            },
        }
    ]

    assert schema_statistics.parse_checks([check]) == expectation


def test_parse_checks_named_builtin_keeps_custom_error():
    """The default error is still recognized for a renamed built-in check."""
    check = pa.Check.greater_than(
        1,
        name="positive",
        error="custom gt error",
    )
    expectation = [
        {
            "min_value": 1,
            "options": {
                "check_name": "greater_than",
                "ignore_na": True,
                "raise_warning": False,
                "name": "positive",
                "error": "custom gt error",
            },
        }
    ]

    assert schema_statistics.parse_checks([check]) == expectation

    unnamed = pa.Check.greater_than(1)
    assert schema_statistics.parse_checks([unnamed]) == [
        {
            "min_value": 1,
            "options": {
                "check_name": "greater_than",
                "ignore_na": True,
                "raise_warning": False,
            },
        }
    ]


def test_parse_checks_unregistered_check_is_still_skipped():
    """Checks with no registry entry are skipped, not looked up by guesswork."""
    check = pa.Check(lambda check_obj: check_obj > 0, name="lambda")

    with pytest.warns(UserWarning, match="Only registered checks"):
        assert schema_statistics.parse_checks([check]) is None


def test_polars_statistics_do_not_mutate_input() -> None:
    """Polars parsing/serializing must not mutate caller or check dicts."""
    pytest.importorskip("polars")
    from pandera.schema_statistics import polars as polars_statistics

    check_stats = {
        "greater_than_or_equal_to": {
            "min_value": 1,
            "options": {"title": "at least one"},
        }
    }
    first = polars_statistics.parse_check_statistics(check_stats)
    second = polars_statistics.parse_check_statistics(check_stats)
    assert first is not None and second is not None
    assert first[0].title == "at least one"
    assert second[0].title == "at least one"
    assert check_stats["greater_than_or_equal_to"]["options"] == {
        "title": "at least one"
    }

    check = pa.Check.greater_than_or_equal_to(1, title="at least one")
    assert polars_statistics.parse_checks([check]) == (
        polars_statistics.parse_checks([check])
    )
    assert check.statistics == {"min_value": 1}


def test_xarray_parse_check_statistics_does_not_mutate_input() -> None:
    """Xarray parsing must not mutate the caller's statistics dict."""
    pytest.importorskip("xarray")
    from pandera.schema_statistics import xarray as xarray_statistics

    check_stats = {
        "greater_than_or_equal_to": {
            "min_value": 1,
            "options": {"title": "at least one"},
        }
    }
    first = xarray_statistics.parse_check_statistics(check_stats)
    second = xarray_statistics.parse_check_statistics(check_stats)
    assert first is not None and second is not None
    assert first[0].title == "at least one"
    assert second[0].title == "at least one"
    assert check_stats["greater_than_or_equal_to"]["options"] == {
        "title": "at least one"
    }
