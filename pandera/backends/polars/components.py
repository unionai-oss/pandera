"""Validation backend for polars components."""

import warnings
from collections.abc import Callable, Iterable
from typing import Any, Optional, cast

import polars as pl

from pandera.api.base.error_handler import ErrorHandler, get_error_category
from pandera.api.polars.components import Column
from pandera.api.polars.types import PolarsData
from pandera.backends.base import CoreCheckResult
from pandera.backends.polars.base import PolarsSchemaBackend, is_float_dtype
from pandera.backends.polars.utils import horizontal_concat
from pandera.backends.utils import convert_uniquesettings
from pandera.config import ValidationDepth, ValidationScope, get_config_context
from pandera.constants import CHECK_OUTPUT_KEY
from pandera.errors import (
    ParserError,
    SchemaDefinitionError,
    SchemaError,
    SchemaErrorReason,
    SchemaErrors,
)
from pandera.validation_depth import validate_scope, validation_type


class ColumnBackend(PolarsSchemaBackend):
    """Column backend for polars LazyFrames."""

    def preprocess(self, check_obj, inplace: bool = False):
        """Returns a copy of the object if inplace is False."""
        # NOTE: is this even necessary?
        return check_obj if inplace else check_obj.clone()

    def validate(
        self,
        check_obj: pl.LazyFrame,
        schema: Column,
        *,
        head: int | None = None,
        tail: int | None = None,
        sample: int | None = None,
        random_state: int | None = None,
        lazy: bool = False,
        inplace: bool = False,
    ) -> pl.LazyFrame:
        if inplace:
            warnings.warn(
                "setting inplace=True will have no effect.",
                stacklevel=2,
            )

        if schema.name is None:
            raise SchemaDefinitionError(
                "Column schema must have a name specified."
            )

        error_handler = ErrorHandler(lazy)
        check_obj = self.preprocess(check_obj, inplace)

        if getattr(schema, "drop_invalid_rows", False) and not lazy:
            raise SchemaDefinitionError(
                "When drop_invalid_rows is True, lazy must be set to True."
            )

        core_parsers: list[Callable[..., Any]] = [
            self.coerce_dtype,
            self.set_default,
        ]

        for parser in core_parsers:
            try:
                check_obj = parser(check_obj, schema)
            except SchemaError as exc:
                error_handler.collect_error(
                    get_error_category(exc.reason_code),
                    exc.reason_code,
                    exc,
                )
            except SchemaErrors as exc:
                error_handler.collect_errors(exc.schema_errors)

        if getattr(schema, "regex", False):
            # Validate each regex-matched column separately so errors report
            # the actual column name (e.g. "var_3") instead of the pattern
            # (e.g. "var_.+").
            column_keys_to_check = list(
                self.get_regex_columns(schema, check_obj)
            )
            if not column_keys_to_check:
                if schema.required:
                    raise SchemaError(
                        schema=schema,
                        data=check_obj,
                        message=(
                            f"Column regex name='{schema.selector}' did not "
                            "match any columns in the dataframe. Update the "
                            "regex pattern so that it matches at least one "
                            "column."
                        ),
                        failure_cases=check_obj.collect_schema().names(),
                        check=f"no_regex_column_match('{schema.selector}')",
                        reason_code=SchemaErrorReason.INVALID_COLUMN_NAME,
                    )
                # An optional (required=False) regex column that matches no
                # columns has nothing to validate, so skip it instead of
                # raising, mirroring the pandas backend (see issue #2364).
                return check_obj
            _orig_name = schema.name
            _orig_regex = schema.regex
            for column_name in column_keys_to_check:
                single_col_obj = check_obj.select(pl.col(column_name))
                schema.name = column_name
                schema.regex = False
                try:
                    error_handler = self.run_checks_and_handle_errors(
                        error_handler,
                        schema,
                        single_col_obj,
                        head=head,
                        tail=tail,
                        sample=sample,
                        random_state=random_state,
                    )
                finally:
                    schema.name = _orig_name
                    schema.regex = _orig_regex
        else:
            error_handler = self.run_checks_and_handle_errors(
                error_handler,
                schema,
                check_obj,
                head=head,
                tail=tail,
                sample=sample,
                random_state=random_state,
            )

        if error_handler.collected_errors:
            if lazy:
                if getattr(schema, "drop_invalid_rows", False):
                    check_obj = self.drop_invalid_rows(
                        check_obj, error_handler
                    )
                else:
                    raise SchemaErrors(
                        schema=schema,
                        schema_errors=error_handler.schema_errors,
                        data=check_obj,
                    )
            else:
                raise error_handler.schema_errors[0]

        return check_obj

    def get_regex_columns(self, schema, check_obj) -> Iterable:
        return check_obj.select(pl.col(schema.selector)).collect_schema()

    def run_checks_and_handle_errors(
        self,
        error_handler: ErrorHandler,
        schema,
        check_obj: pl.LazyFrame,
        **subsample_kwargs,
    ):
        """Run checks on schema"""

        check_obj_subsample = self.subsample(check_obj, **subsample_kwargs)

        core_checks = [
            self.check_nullable,
            self.check_unique,
            self.check_dtype,
            self.run_checks,
        ]
        args = (check_obj_subsample, schema)
        for core_check in core_checks:
            results = core_check(*args)
            if isinstance(results, CoreCheckResult):
                results = [results]
            results = cast(list[CoreCheckResult], results)
            for result in results:
                if result.passed:
                    continue

                if result.schema_error is not None:
                    error = result.schema_error
                else:
                    assert result.reason_code is not None
                    error = SchemaError(
                        schema=schema,
                        data=check_obj,
                        message=result.message,
                        failure_cases=result.failure_cases,
                        check=result.check,
                        check_index=result.check_index,
                        check_output=result.check_output,
                        reason_code=result.reason_code,
                        column_name=schema.name,
                    )
                    error_handler.collect_error(
                        get_error_category(result.reason_code),
                        result.reason_code,
                        error,
                        original_exc=result.original_exc,
                    )

        return error_handler

    def coerce_dtype(
        self,
        check_obj: pl.LazyFrame,
        schema=None,
    ) -> pl.LazyFrame:
        """Coerce type of a pd.Series by type specified in dtype.

        :param check_obj: LazyFrame to coerce
        :returns: coerced LazyFrame
        """
        assert schema is not None, "The `schema` argument must be provided."
        if schema.dtype is None or not schema.coerce:
            return check_obj

        config_ctx = get_config_context(validation_depth_default=None)
        coerce_fn: Callable[[pl.LazyFrame], pl.LazyFrame] = (
            schema.dtype.coerce
            if config_ctx.validation_depth == ValidationDepth.SCHEMA_ONLY
            else schema.dtype.try_coerce
        )

        try:
            return coerce_fn(check_obj)
        except ParserError as exc:
            raise SchemaError(
                schema=schema,
                data=check_obj,
                message=(
                    f"Error while coercing '{schema.selector}' to type "
                    f"{schema.dtype}: {exc}"
                ),
                check=f"coerce_dtype('{schema.dtype}')",
                reason_code=SchemaErrorReason.DATATYPE_COERCION,
            ) from exc

    @validate_scope(scope=ValidationScope.DATA)
    def check_nullable(
        self,
        check_obj: pl.LazyFrame,
        schema,
    ) -> list[CoreCheckResult]:
        """Check if a column is nullable.

        This check considers nulls and nan values as effectively equivalent.
        """
        if schema.nullable:
            return [
                CoreCheckResult(
                    passed=True,
                    check="not_nullable",
                    reason_code=SchemaErrorReason.SERIES_CONTAINS_NULLS,
                )
            ]

        expr = pl.col(schema.selector).is_not_null()
        if is_float_dtype(check_obj, schema.selector):
            expr = expr & pl.col(schema.selector).is_not_nan()

        isna = check_obj.select(expr)
        passed = isna.select([pl.col("*").all()]).collect()
        results = []
        for column in isna.collect_schema().names():
            if passed.select(column).item():
                continue
            failure_cases = (
                horizontal_concat(
                    items=[
                        check_obj,
                        isna.select(pl.col(column).alias(CHECK_OUTPUT_KEY)),
                    ]
                )
                .filter(pl.col(CHECK_OUTPUT_KEY).not_())
                .select(column)
                .collect()
            )
            results.append(
                CoreCheckResult(
                    passed=cast(bool, passed.select(column).item()),
                    check_output=isna.collect().rename(
                        {column: CHECK_OUTPUT_KEY}
                    ),
                    check="not_nullable",
                    reason_code=SchemaErrorReason.SERIES_CONTAINS_NULLS,
                    message=(
                        f"non-nullable column '{schema.selector}' contains "
                        f"null values"
                    ),
                    failure_cases=failure_cases,
                )
            )
        return results

    @validate_scope(scope=ValidationScope.DATA)
    def check_unique(
        self,
        check_obj: pl.LazyFrame,
        schema,
    ) -> list[CoreCheckResult]:
        check_name = "field_uniqueness"
        if not schema.unique:
            return [
                CoreCheckResult(
                    passed=True,
                    check=check_name,
                    reason_code=SchemaErrorReason.SERIES_CONTAINS_DUPLICATES,
                )
            ]

        keep = convert_uniquesettings(schema.report_duplicates)
        if keep == "first":
            is_duplicated = pl.col("*").is_first_distinct().not_()
        elif keep == "last":
            is_duplicated = pl.col("*").is_last_distinct().not_()
        else:
            is_duplicated = pl.col("*").is_duplicated()

        results = []
        duplicates = (
            check_obj.select(schema.selector).collect().select(is_duplicated)
        )
        for column in duplicates.columns:
            if duplicates.select(pl.col(column).any()).item():
                failure_cases = (
                    horizontal_concat(
                        items=[
                            check_obj,
                            duplicates.select(
                                pl.col(column).alias("_duplicated")
                            ).lazy(),
                        ]
                    )
                    .filter(pl.col("_duplicated"))
                    .select(column)
                    .collect()
                )
                results.append(
                    CoreCheckResult(
                        passed=False,
                        check=check_name,
                        check_output=duplicates.select(
                            pl.col(column).not_().alias(CHECK_OUTPUT_KEY)
                        ),
                        reason_code=SchemaErrorReason.SERIES_CONTAINS_DUPLICATES,
                        message=(
                            f"column '{schema.selector}' "
                            f"not unique:\n{failure_cases}"
                        ),
                        failure_cases=failure_cases,
                    )
                )

        return results

    @validate_scope(scope=ValidationScope.SCHEMA)
    def check_dtype(
        self,
        check_obj: pl.LazyFrame,
        schema: Column,
    ) -> list[CoreCheckResult]:
        passed = True
        failure_cases = None
        msg = None

        if schema.dtype is None:
            return [
                CoreCheckResult(
                    passed=passed,
                    check=f"dtype('{schema.dtype}')",
                    reason_code=SchemaErrorReason.WRONG_DATATYPE,
                    message=msg,
                    failure_cases=failure_cases,
                )
            ]

        results = []
        check_obj_subset = check_obj.select(schema.selector)
        for column, obj_dtype in check_obj_subset.collect_schema().items():
            results.append(
                CoreCheckResult(
                    passed=schema.dtype.check(
                        obj_dtype,
                        PolarsData(check_obj_subset, schema.selector),
                    ),
                    check=f"dtype('{schema.dtype}')",
                    reason_code=SchemaErrorReason.WRONG_DATATYPE,
                    message=(
                        f"expected column '{column}' to have type "
                        f"{schema.dtype}, got {obj_dtype}"
                    ),
                    failure_cases=str(obj_dtype),
                )
            )
        return results

    @validate_scope(scope=ValidationScope.DATA)
    def run_checks(self, check_obj, schema) -> list[CoreCheckResult]:
        check_results: list[CoreCheckResult] = []
        for check_index, check in enumerate(schema.checks):
            try:
                check_results.append(
                    self.run_check(
                        check_obj,
                        schema,
                        check,
                        check_index,
                        schema.selector,
                    )
                )
            except Exception as err:
                # catch other exceptions that may occur when executing the Check
                err_msg = f'"{err.args[0]}"' if err.args else ""
                msg = f"{err.__class__.__name__}({err_msg})"
                check_results.append(
                    CoreCheckResult(
                        passed=False,
                        check=check,
                        check_index=check_index,
                        reason_code=SchemaErrorReason.CHECK_ERROR,
                        message=msg,
                        failure_cases=msg,
                        original_exc=err,
                    )
                )
        return check_results

    def set_default(self, check_obj: pl.LazyFrame, schema) -> pl.LazyFrame:
        """Set default values for columns with missing values."""
        if hasattr(schema, "default") and schema.default is None:
            return check_obj

        if isinstance(schema.default, pl.Expr):
            default_value = schema.default
        else:
            default_value = pl.lit(schema.default, dtype=schema.dtype.type)
        expr = pl.col(schema.selector)
        if is_float_dtype(check_obj, schema.selector):
            expr = expr.fill_nan(default_value).fill_null(default_value)
        else:
            expr = expr.fill_null(default_value)

        return check_obj.with_columns(expr)
