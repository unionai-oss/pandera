"""Polars parsing, validation, and error-reporting backends."""

import warnings
from collections import defaultdict
from typing import Optional

import polars as pl

from pandera.api.base.error_handler import ErrorHandler
from pandera.api.polars.types import CheckResult, PolarsFrame
from pandera.backends.base import BaseSchemaBackend, CoreCheckResult
from pandera.config import ValidationDepth, get_config_context
from pandera.constants import CHECK_OUTPUT_KEY
from pandera.errors import (
    FailureCaseMetadata,
    SchemaError,
    SchemaErrorReason,
    SchemaWarning,
)


def is_float_dtype(check_obj: pl.LazyFrame, selector):
    """Check if a column/selector is a float."""
    return all(
        dtype in {pl.Float32, pl.Float64}
        for dtype in check_obj.select(pl.col(selector))
        .collect_schema()
        .dtypes()
    )


class PolarsSchemaBackend(BaseSchemaBackend):
    """Backend for Polars LazyFrame schema."""

    def subsample(
        self,
        check_obj: PolarsFrame,
        head: int | None = None,
        tail: int | None = None,
        sample: int | None = None,
        random_state: int | None = None,
    ) -> PolarsFrame:
        obj_subsample = []
        if head is not None:
            obj_subsample.append(check_obj.head(head))
        if tail is not None:
            obj_subsample.append(check_obj.tail(tail))
        if sample is not None:
            if isinstance(check_obj, pl.LazyFrame):
                raise NotImplementedError(
                    "Sample is not pl.LazyFrame inputs as polars does not implement LazyFrame.sample. "
                    "Instead either pass a pl.DataFrame, or validate a subset using head/tail."
                )
            obj_subsample.append(check_obj.sample(sample, seed=random_state))
        return (
            check_obj
            if not obj_subsample
            else pl.concat(obj_subsample).unique()
        )

    def _sample_for_drop(
        self,
        check_obj: PolarsFrame,
        head: int | None,
        tail: int | None,
        sample: int | None,
        random_state: int | None,
    ) -> tuple[PolarsFrame, pl.Series | None]:
        """Keep row positions from the same sample used for validation."""
        if head is None and tail is None and sample is None:
            return check_obj, None
        args = (head, tail, sample, random_state)
        depth = get_config_context().validation_depth
        if depth == ValidationDepth.SCHEMA_ONLY:
            return self.subsample(check_obj, *args), None

        key = "__pandera_row__"
        names = check_obj.collect_schema().names()
        while key in names:
            key += "_"
        rows = self.subsample(check_obj.with_row_index(key), *args)
        if isinstance(rows, pl.LazyFrame):
            sampled = rows.collect()
            return sampled.drop(key).lazy(), sampled[key]
        return rows.drop(key), rows[key]

    def run_check(
        self,
        check_obj: pl.LazyFrame,
        schema,
        check,
        check_index: int,
        *args,
    ) -> CoreCheckResult:
        """Handle check results, raising SchemaError on check failure.

        :param check_obj: data object to be validated.
        :param schema: pandera schema object
        :param check: Check object used to validate pandas object.
        :param check_index: index of check in the schema component check list.
        :param args: arguments to pass into check object.
        :returns: True if check results pass or check.raise_warning=True, otherwise
            False.
        """
        check_result: CheckResult = check(check_obj, *args)

        passed = check_result.check_passed.collect().item()
        failure_cases = None
        message = None

        if not passed:
            if check_result.failure_cases is None:
                # encode scalar False values explicitly
                failure_cases = passed
                message = (
                    f"{schema.__class__.__name__} '{schema.name}' failed "
                    f"{check_index}: {check}"
                )
            else:
                # use check_result
                _failure_cases = check_result.failure_cases
                if CHECK_OUTPUT_KEY in _failure_cases.collect_schema():
                    _failure_cases = _failure_cases.drop(CHECK_OUTPUT_KEY)

                failure_cases = _failure_cases.collect()
                failure_cases_msg = failure_cases.head().rows(named=True)
                message = (
                    f"{schema.__class__.__name__} '{schema.name}' failed "
                    f"validator number {check_index}: "
                    f"{check} failure case examples: {failure_cases_msg}"
                )

            # raise a warning without exiting if the check is specified to do so
            # but make sure the check passes
            if check.raise_warning:
                warnings.warn(
                    message,
                    SchemaWarning,
                    stacklevel=2,
                )
                return CoreCheckResult(
                    passed=True,
                    check=check,
                    reason_code=SchemaErrorReason.DATAFRAME_CHECK,
                )
        return CoreCheckResult(
            passed=passed,
            check=check,
            check_index=check_index,
            check_output=check_result.check_output.collect(),
            reason_code=SchemaErrorReason.DATAFRAME_CHECK,
            message=message,
            failure_cases=failure_cases,
        )

    def failure_cases_metadata(
        self,
        schema_name: str,
        schema_errors: list[SchemaError],
    ) -> FailureCaseMetadata:
        """Create failure cases metadata required for SchemaErrors exception."""
        error_counts: dict[str, int] = defaultdict(int)

        failure_case_collection = []

        for err in schema_errors:
            error_counts[err.reason_code] += 1

            check_identifier = (
                None
                if err.check is None
                else (
                    err.check
                    if isinstance(err.check, str)
                    else (
                        err.check.error
                        if err.check.error is not None
                        else (
                            err.check.name
                            if err.check.name is not None
                            else str(err.check)
                        )
                    )
                )
            )

            if isinstance(err.failure_cases, pl.LazyFrame):
                raise NotImplementedError

            if isinstance(err.failure_cases, pl.DataFrame):
                failure_cases_df = err.failure_cases

                # get row number of the failure cases
                assert err.check_output is not None
                _index_lf = err.check_output.with_row_index("index")

                index = _index_lf.filter(pl.col(CHECK_OUTPUT_KEY).eq(False))[
                    "index"
                ]
                if len(err.failure_cases.columns) > 1:
                    # for boolean dataframe check results, reduce failure cases
                    # to a struct column
                    failure_cases_df = err.failure_cases.with_columns(
                        failure_case=pl.Series(
                            err.failure_cases.rows(named=True)
                        )
                    ).select(pl.col.failure_case.struct.json_encode())
                else:
                    failure_cases_df = err.failure_cases.rename(
                        {err.failure_cases.columns[0]: "failure_case"}
                    )

                # Nested dtypes (List, Array, Struct, and arbitrary
                # nestings thereof) cannot be cast directly to Utf8.
                # JSON-encode via a singleton struct wrapper, then
                # strip the wrapper so the failure-case report keeps
                # the column's own shape.
                failure_case_dtype = failure_cases_df.schema["failure_case"]
                if isinstance(
                    failure_case_dtype, (pl.List, pl.Array, pl.Struct)
                ):
                    failure_cases_df = failure_cases_df.with_columns(
                        failure_case=(
                            pl.struct(pl.col("failure_case").alias("v"))
                            .struct.json_encode()
                            .str.slice(5)
                            .str.head(-1)
                        )
                    )

                failure_cases_df = failure_cases_df.with_columns(
                    schema_context=pl.lit(err.schema.__class__.__name__),
                    column=pl.lit(err.schema.name),
                    check=pl.lit(check_identifier),
                    check_number=pl.lit(err.check_index),
                    index=index.limit(failure_cases_df.shape[0]),
                ).cast(
                    {
                        "failure_case": pl.Utf8,
                        "column": pl.String,
                        "index": pl.Int32,
                        "check_number": pl.Int32,
                    }
                )

            else:
                scalar_failure_cases = defaultdict(list)
                scalar_failure_cases["failure_case"].append(err.failure_cases)
                scalar_failure_cases["schema_context"].append(
                    err.schema.__class__.__name__
                )
                scalar_failure_cases["column"].append(err.schema.name)
                scalar_failure_cases["check"].append(check_identifier)
                scalar_failure_cases["check_number"].append(err.check_index)
                scalar_failure_cases["index"].append(None)
                failure_cases_df = pl.DataFrame(scalar_failure_cases).cast(
                    {
                        "check_number": pl.Int32,
                        "column": pl.String,
                        "index": pl.Int32,
                    }
                )

            failure_case_collection.append(failure_cases_df)

        failure_cases = pl.concat(failure_case_collection)

        error_handler = ErrorHandler()
        error_handler.collect_errors(schema_errors)
        error_dicts = {}

        def defaultdict_to_dict(d):
            if isinstance(d, defaultdict):
                d = {k: defaultdict_to_dict(v) for k, v in d.items()}
            return d

        if error_handler.collected_errors:
            error_dicts = error_handler.summarize(schema_name=schema_name)
            error_dicts = defaultdict_to_dict(error_dicts)

        error_counts = defaultdict(int)  # type: ignore
        for error in error_handler.collected_errors:
            error_counts[error["reason_code"].name] += 1

        return FailureCaseMetadata(
            failure_cases=failure_cases,
            message=error_dicts,
            error_counts=error_counts,
        )

    def drop_invalid_rows(
        self,
        check_obj: PolarsFrame,
        error_handler: ErrorHandler,
        positions: pl.Series | None = None,
        parser_errors: int = 0,
    ) -> PolarsFrame:
        """Remove invalid elements in a check obj according to failures caught by the error handler."""
        errors = error_handler.schema_errors
        if positions is None or len(errors) == parser_errors:
            return check_obj.filter(self._valid_rows(errors))

        valid = self._valid_rows(errors[parser_errors:])
        failed = positions.filter(~valid)
        keep = ~pl.int_range(pl.len()).is_in(failed.to_list())
        if parser_errors:
            # Apply both masks before filtering changes the row positions.
            keep = keep & self._valid_rows(errors[:parser_errors])
        return check_obj.filter(keep)

    @staticmethod
    def _valid_rows(errors: list[SchemaError]) -> pl.Series:
        check_outputs = pl.DataFrame(
            {str(i): err.check_output for i, err in enumerate(errors)}
        )
        return check_outputs.select(
            valid_rows=pl.fold(
                acc=pl.lit(True),
                function=lambda acc, x: acc & x,
                exprs=pl.col(pl.Boolean),
            )
        )["valid_rows"]
