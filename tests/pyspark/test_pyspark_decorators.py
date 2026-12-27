"""This module is to test the behaviour change based on defined config in pandera"""

import json
import logging
from contextlib import nullcontext as does_not_raise
from typing import Union

import pyspark.sql.types as T
import pytest
from pyspark.sql import DataFrame, Row

import pandera.pyspark as pa
from pandera.backends.pyspark.decorators import cache_check_obj
from pandera.config import CONFIG, config_context
from pandera.errors import SchemaError, SchemaErrors
from pandera.pyspark import Check, Column, DataFrameSchema
from pandera.typing.pyspark_sql import DataFrame as TypedDataFrame
from tests.pyspark.conftest import spark_df

pytestmark = pytest.mark.parametrize(
    "spark_session", ["spark", "spark_connect"]
)


class TestPanderaDecorators:
    """Class to test all the different configs types"""

    sample_data = [("Bread", 9), ("Cutter", 15)]

    def test_cache_dataframe_requirements(
        self, spark_session, sample_spark_schema, request
    ):
        """Validates if decorator can only be applied in a proper function."""
        # Set expected properties in Config object
        spark = request.getfixturevalue(spark_session)
        input_df = spark_df(spark, self.sample_data, sample_spark_schema)

        class FakeDataFrameSchemaBackend:
            """Class that simulates DataFrameSchemaBackend class."""

            @cache_check_obj()
            def func_w_check_obj_args(self, check_obj: DataFrame, /):
                """Right function to use this decorator, check_obj as arg."""
                return check_obj.columns

            @cache_check_obj()
            def func_w_check_obj_kwargs(self, *, check_obj: DataFrame = None):
                """Right function to use this decorator, check_obj as kwarg."""
                return check_obj.columns

            @cache_check_obj()
            def func_wo_check_obj(self, message: str):
                """Wrong function to use this decorator."""
                return message

        with config_context(cache_dataframe=True):
            # Check for a function that does have a `check_obj` as arg
            with does_not_raise():
                instance = FakeDataFrameSchemaBackend()
                _ = instance.func_w_check_obj_args(input_df)

            # Check for a function that does have a `check_obj` as kwarg
            with does_not_raise():
                instance = FakeDataFrameSchemaBackend()
                _ = instance.func_w_check_obj_kwargs(check_obj=input_df)

            # Check for a wrong function, that does not have a `check_obj`
            with pytest.raises(ValueError):
                instance = FakeDataFrameSchemaBackend()
                _ = instance.func_wo_check_obj("wrong")

    @pytest.mark.parametrize(
        "cache_enabled,keep_cache_enabled,"
        "expected_caching_message,expected_unpersisting_message",
        [
            pytest.param(
                True,
                True,
                True,
                None,
                marks=pytest.mark.xfail(
                    CONFIG.use_narwhals_backend,
                    reason=(
                        "narwhals backend does not use PySpark caching "
                        "decorators; cache/unpersist log messages are not "
                        "emitted"
                    ),
                    strict=True,
                ),
            ),
            pytest.param(
                True,
                False,
                True,
                True,
                marks=pytest.mark.xfail(
                    CONFIG.use_narwhals_backend,
                    reason=(
                        "narwhals backend does not use PySpark caching "
                        "decorators; cache/unpersist log messages are not "
                        "emitted"
                    ),
                    strict=True,
                ),
            ),
            pytest.param(
                False,
                True,
                None,
                None,
                marks=pytest.mark.xfail(
                    CONFIG.use_narwhals_backend,
                    reason=(
                        "narwhals backend raises SchemaErrors when price_val "
                        "column is missing from the DataFrame; native PySpark "
                        "attaches errors lazily and returns a DataFrame"
                    ),
                    strict=True,
                ),
            ),
            pytest.param(
                False,
                False,
                None,
                None,
                marks=pytest.mark.xfail(
                    CONFIG.use_narwhals_backend,
                    reason=(
                        "narwhals backend raises SchemaErrors when price_val "
                        "column is missing from the DataFrame; native PySpark "
                        "attaches errors lazily and returns a DataFrame"
                    ),
                    strict=True,
                ),
            ),
        ],
        scope="function",
    )
    def test_cache_dataframe_settings(
        self,
        spark_session,
        sample_spark_schema,
        cache_enabled,
        keep_cache_enabled,
        expected_caching_message,
        expected_unpersisting_message,
        caplog,
        request,
    ):
        """This function validates that caching/unpersisting works as expected."""
        # Set expected properties in Config object
        # Prepare test data
        spark = request.getfixturevalue(spark_session)
        input_df = spark_df(spark, self.sample_data, sample_spark_schema)
        pandera_schema = DataFrameSchema(
            {
                "product": Column(T.StringType(), Check.str_startswith("B")),
                "price_val": Column(T.IntegerType()),
            }
        )

        # Capture log message
        with config_context(
            cache_dataframe=cache_enabled,
            keep_cached_dataframe=keep_cache_enabled,
        ):
            with caplog.at_level(logging.DEBUG, logger="pandera"):
                df_out = pandera_schema.validate(input_df)

        # Assertions
        assert isinstance(df_out, DataFrame)

        CACHE_MESSAGE = "Caching dataframe..."
        UNPERSIST_MESSAGE = "Unpersisting dataframe..."
        if expected_caching_message:
            assert CACHE_MESSAGE in caplog.text, (
                "Debugging info has no information about caching the dataframe."
            )
        else:
            assert CACHE_MESSAGE not in caplog.text, (
                "Debugging info has information about caching. It shouldn't."
            )

        if expected_unpersisting_message:
            assert UNPERSIST_MESSAGE in caplog.text, (
                "Debugging info has no information about unpersisting the dataframe."
            )
        else:
            assert UNPERSIST_MESSAGE not in caplog.text, (
                "Debugging info has information about unpersisting. It shouldn't."
            )


class _OnlyZeroesSchema(pa.DataFrameModel):
    a: T.IntegerType = pa.Field(eq=0)


class _OnlyOnesSchema(pa.DataFrameModel):
    a: T.IntegerType = pa.Field(eq=1)


class _StrictModel(pa.DataFrameModel):
    a: T.IntegerType = pa.Field()

    class Config:
        strict = True


class _ExtendedModel(pa.DataFrameModel):
    a: T.IntegerType = pa.Field()
    b: T.IntegerType = pa.Field()

    class Config:
        strict = True


class TestCheckTypesUnion:
    """Tests for @pa.check_types with Union schema annotations in PySpark."""

    @staticmethod
    def _make_int_df(spark, values: list[int]) -> DataFrame:
        schema = T.StructType([T.StructField("a", T.IntegerType(), False)])
        return spark_df(spark, [(v,) for v in values], schema)

    def test_check_types_union_valid_inputs(self, spark_session, request):
        """@pa.check_types accepts DataFrames matching either Union branch."""
        spark = request.getfixturevalue(spark_session)

        @pa.check_types
        def return_zeros_or_ones(
            df: Union[
                TypedDataFrame[_OnlyZeroesSchema],
                TypedDataFrame[_OnlyOnesSchema],
            ],
        ) -> Union[
            TypedDataFrame[_OnlyZeroesSchema],
            TypedDataFrame[_OnlyOnesSchema],
        ]:
            return df

        df_0 = self._make_int_df(spark, [0, 0])
        df_1 = self._make_int_df(spark, [1, 1])

        out_0 = return_zeros_or_ones(df_0)
        out_1 = return_zeros_or_ones(df_1)

        assert isinstance(out_0, DataFrame)
        assert isinstance(out_1, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out_0.pandera.errors == {}
            assert out_0.pandera.schema.name == "_OnlyZeroesSchema"
            assert out_1.pandera.errors == {}
            assert out_1.pandera.schema.name == "_OnlyOnesSchema"

    def test_check_types_union_invalid_input_raises_serializable_errors(
        self, spark_session, request
    ):
        """Failing all Union schemas raises SchemaErrors with valid JSON str()."""
        spark = request.getfixturevalue(spark_session)

        @pa.check_types
        def return_zeros_or_ones(
            df: Union[
                TypedDataFrame[_OnlyZeroesSchema],
                TypedDataFrame[_OnlyOnesSchema],
            ],
        ) -> Union[
            TypedDataFrame[_OnlyZeroesSchema],
            TypedDataFrame[_OnlyOnesSchema],
        ]:
            return df

        # Valid dtype, but values fail both eq=0 and eq=1
        df_2 = self._make_int_df(spark, [2, 2])
        with pytest.raises(SchemaErrors) as exc_info:
            return_zeros_or_ones(df_2)

        exc = exc_info.value
        assert len(exc.schema_errors) == 2
        parsed = json.loads(str(exc))
        assert "DATA" in parsed
        checks = [
            entry["check"] for entry in parsed["DATA"]["DATAFRAME_CHECK"]
        ]
        assert "equal_to(0)" in checks
        assert "equal_to(1)" in checks
        assert exc.error_counts["DATAFRAME_CHECK"] == 2

        # Exact issue #1801 scenario: Row(a=0) infers LongType vs IntegerType.
        # Previously raised SchemaErrors whose __str__() crashed with
        # "<exception str() failed>".
        df_long = spark.createDataFrame([Row(a=0), Row(a=0)])
        with pytest.raises(SchemaErrors) as long_exc_info:
            return_zeros_or_ones(df_long)

        long_parsed = json.loads(str(long_exc_info.value))
        assert "SCHEMA" in long_parsed
        assert "WRONG_DATATYPE" in long_parsed["SCHEMA"]

    def test_check_types_union_pipe_syntax(self, spark_session, request):
        """PEP 604 `|` union syntax works for PySpark @pa.check_types."""
        spark = request.getfixturevalue(spark_session)

        @pa.check_types
        def return_zeros_or_ones(
            df: TypedDataFrame[_OnlyZeroesSchema]
            | TypedDataFrame[_OnlyOnesSchema],
        ) -> (
            TypedDataFrame[_OnlyZeroesSchema] | TypedDataFrame[_OnlyOnesSchema]
        ):
            return df

        df_0 = self._make_int_df(spark, [0, 0])
        df_1 = self._make_int_df(spark, [1, 1])
        df_2 = self._make_int_df(spark, [2, 2])

        assert isinstance(return_zeros_or_ones(df_0), DataFrame)
        assert isinstance(return_zeros_or_ones(df_1), DataFrame)
        with pytest.raises(SchemaErrors) as exc_info:
            return_zeros_or_ones(df_2)
        parsed = json.loads(str(exc_info.value))
        assert "DATA" in parsed

    def test_check_types_union_return_validation(self, spark_session, request):
        """Return annotation Union validation accepts valid and rejects invalid outputs."""
        spark = request.getfixturevalue(spark_session)
        df_0 = self._make_int_df(spark, [0, 0])
        df_1 = self._make_int_df(spark, [1, 1])
        df_2 = self._make_int_df(spark, [2, 2])

        @pa.check_types
        def swap_to_ones(
            df: Union[
                TypedDataFrame[_OnlyZeroesSchema],
                TypedDataFrame[_OnlyOnesSchema],
            ],
        ) -> Union[
            TypedDataFrame[_OnlyZeroesSchema],
            TypedDataFrame[_OnlyOnesSchema],
        ]:
            return df_1

        @pa.check_types
        def return_invalid(
            df: Union[
                TypedDataFrame[_OnlyZeroesSchema],
                TypedDataFrame[_OnlyOnesSchema],
            ],
        ) -> Union[
            TypedDataFrame[_OnlyZeroesSchema],
            TypedDataFrame[_OnlyOnesSchema],
        ]:
            return df_2

        out = swap_to_ones(df_0)
        assert isinstance(out, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out.pandera.errors == {}
            assert out.pandera.schema.name == "_OnlyOnesSchema"

        with pytest.raises(SchemaErrors) as exc_info:
            return_invalid(df_0)
        parsed = json.loads(str(exc_info.value))
        assert "DATA" in parsed

    def test_check_types_union_lazy(self, spark_session, request):
        """@pa.check_types(lazy=True) tries all Union branches in PySpark."""
        spark = request.getfixturevalue(spark_session)

        @pa.check_types(lazy=True)
        def return_zeros_or_ones(
            df: Union[
                TypedDataFrame[_OnlyZeroesSchema],
                TypedDataFrame[_OnlyOnesSchema],
            ],
        ) -> Union[
            TypedDataFrame[_OnlyZeroesSchema],
            TypedDataFrame[_OnlyOnesSchema],
        ]:
            return df

        df_0 = self._make_int_df(spark, [0, 0])
        df_1 = self._make_int_df(spark, [1, 1])
        df_2 = self._make_int_df(spark, [2, 2])

        # Matching 1st branch
        out_0 = return_zeros_or_ones(df_0)
        assert isinstance(out_0, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out_0.pandera.errors == {}
            assert out_0.pandera.schema.name == "_OnlyZeroesSchema"

        # Matching 2nd branch (must not short-circuit on 1st branch's errors)
        out_1 = return_zeros_or_ones(df_1)
        assert isinstance(out_1, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out_1.pandera.errors == {}
            assert out_1.pandera.schema.name == "_OnlyOnesSchema"

        # Failing all branches
        if CONFIG.use_narwhals_backend:
            with pytest.raises(SchemaErrors) as exc_info:
                return_zeros_or_ones(df_2)
            parsed = json.loads(str(exc_info.value))
            assert "DATA" in parsed
        else:
            out_2 = return_zeros_or_ones(df_2)
            assert isinstance(out_2, DataFrame)
            errors = out_2.pandera.errors
            assert errors
            # Must be JSON-serializable and report failures from both schemas
            json.dumps(errors)
            entries = errors["DATA"]["DATAFRAME_CHECK"]
            schemas = {entry["schema"] for entry in entries}
            checks = {entry["check"] for entry in entries}
            assert schemas == {"_OnlyZeroesSchema", "_OnlyOnesSchema"}
            assert checks == {"equal_to(0)", "equal_to(1)"}

    def test_check_types_union_lazy_return_validation(
        self, spark_session, request
    ):
        """@pa.check_types(lazy=True) validates return Union annotations."""
        spark = request.getfixturevalue(spark_session)
        df_0 = self._make_int_df(spark, [0, 0])
        df_1 = self._make_int_df(spark, [1, 1])
        df_2 = self._make_int_df(spark, [2, 2])

        @pa.check_types(lazy=True)
        def swap_to_ones(
            df: TypedDataFrame[_OnlyZeroesSchema]
            | TypedDataFrame[_OnlyOnesSchema],
        ) -> (
            TypedDataFrame[_OnlyZeroesSchema] | TypedDataFrame[_OnlyOnesSchema]
        ):
            return df_1

        @pa.check_types(lazy=True)
        def return_invalid(
            df: TypedDataFrame[_OnlyZeroesSchema]
            | TypedDataFrame[_OnlyOnesSchema],
        ) -> (
            TypedDataFrame[_OnlyZeroesSchema] | TypedDataFrame[_OnlyOnesSchema]
        ):
            return df_2

        out_valid = swap_to_ones(df_0)
        assert isinstance(out_valid, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out_valid.pandera.errors == {}
            assert out_valid.pandera.schema.name == "_OnlyOnesSchema"

        if CONFIG.use_narwhals_backend:
            with pytest.raises(SchemaErrors):
                return_invalid(df_0)
        else:
            out_invalid = return_invalid(df_0)
            entries = out_invalid.pandera.errors["DATA"]["DATAFRAME_CHECK"]
            assert {entry["schema"] for entry in entries} == {
                "_OnlyZeroesSchema",
                "_OnlyOnesSchema",
            }

    @pytest.mark.parametrize("lazy", [False, True])
    def test_check_types_union_with_strict_schema(
        self, spark_session, lazy, request
    ):
        """Union falls through when an earlier strict=True schema fails."""
        spark = request.getfixturevalue(spark_session)

        @pa.check_types(lazy=lazy)
        def process(
            df: Union[
                TypedDataFrame[_StrictModel],
                TypedDataFrame[_ExtendedModel],
            ],
        ) -> Union[
            TypedDataFrame[_StrictModel],
            TypedDataFrame[_ExtendedModel],
        ]:
            return df

        df_strict = spark_df(
            spark,
            [(1,), (2,)],
            T.StructType([T.StructField("a", T.IntegerType(), False)]),
        )
        df_extended = spark_df(
            spark,
            [(1, 10), (2, 20)],
            T.StructType(
                [
                    T.StructField("a", T.IntegerType(), False),
                    T.StructField("b", T.IntegerType(), False),
                ]
            ),
        )

        out_strict = process(df_strict)
        out_extended = process(df_extended)
        assert isinstance(out_strict, DataFrame)
        assert isinstance(out_extended, DataFrame)
        if not CONFIG.use_narwhals_backend:
            assert out_strict.pandera.errors == {}
            assert out_strict.pandera.schema.name == "_StrictModel"
            assert out_extended.pandera.errors == {}
            assert out_extended.pandera.schema.name == "_ExtendedModel"

    def test_schema_errors_str_handles_missing_reason_code(
        self, spark_session, request
    ):
        """SchemaErrors formatting handles SchemaError with reason_code=None."""
        if CONFIG.use_narwhals_backend:
            pytest.skip(
                "Tests native PysparkSchemaBackend.failure_cases_metadata"
            )

        spark = request.getfixturevalue(spark_session)
        df = self._make_int_df(spark, [0, 0])
        schema = _OnlyZeroesSchema.to_schema()
        err = SchemaError(schema=schema, data=df, message="custom error")

        exc = SchemaErrors(schema=schema, schema_errors=[err], data=df)
        parsed = json.loads(str(exc))
        assert "SCHEMA" in parsed
        assert "SCHEMA_COMPONENT_CHECK" in parsed["SCHEMA"]
        assert exc.error_counts["SCHEMA_COMPONENT_CHECK"] == 1
