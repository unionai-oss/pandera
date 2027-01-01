"""Pydantic integration shared by the PySpark typing generics."""

import functools
import json
from typing import TYPE_CHECKING, Any, get_args

from pandera.config import get_config_context
from pandera.engines import PYDANTIC_V2
from pandera.errors import SchemaError, SchemaErrors, SchemaInitError

if TYPE_CHECKING or PYDANTIC_V2:
    from pydantic import GetCoreSchemaHandler
    from pydantic_core import core_schema


class PydanticIntegrationMixin:
    """Lets pydantic validate PySpark dataframes with a pandera schema.

    This module doesn't import pyspark at the top level, so that it can be
    imported when pyspark is not installed.
    """

    @classmethod
    def _untyped_error(cls) -> TypeError:
        return TypeError(
            f"Expected a typed {cls.__module__}.DataFrame,"
            " e.g. DataFrame[Schema]"
        )

    if TYPE_CHECKING or PYDANTIC_V2:

        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source_type: Any, _handler: "GetCoreSchemaHandler"
        ) -> "core_schema.CoreSchema":
            args = get_args(_source_type)
            if not args:
                raise cls._untyped_error()
            return core_schema.no_info_plain_validator_function(
                functools.partial(cls.pydantic_validate, schema_model=args[0])
            )

    else:

        @classmethod
        def __get_validators__(cls):
            yield cls._pydantic_validate

    @classmethod
    def pydantic_validate(cls, obj: Any, schema_model) -> Any:
        """
        Verify that the input is a PySpark dataframe that meets all schema
        requirements.

        ``pyspark.sql`` validation collects errors in ``df.pandera.errors``
        instead of raising them. Pydantic only knows that a value is invalid if
        its validator raises, so collected errors are raised here.
        """
        from pyspark.pandas import DataFrame as PySparkPandasDataFrame

        from pandera.api.pyspark.container import DataFrameSchema
        from pandera.api.pyspark.types import is_table

        try:
            schema = schema_model.to_schema()
        except SchemaInitError as exc:
            raise ValueError(
                f"Cannot use {cls.__name__} as a pydantic type as its "
                "DataFrameModel cannot be converted to a DataFrameSchema.\n"
                f"Please revisit the model to address the following errors:"
                f"\n{exc}"
            ) from exc

        # The schema decides which kind of dataframe can be validated:
        # pandera.pyspark models validate pyspark.sql dataframes, and
        # pandera.pandas models validate pyspark.pandas dataframes.
        is_sql_schema = isinstance(schema, DataFrameSchema)
        if is_sql_schema:
            expected, valid_type = "pyspark.sql.DataFrame", is_table(obj)
        else:
            expected = "pyspark.pandas.DataFrame"
            valid_type = isinstance(obj, PySparkPandasDataFrame)
        if not valid_type:
            raise ValueError(f"Expected {expected}, found {type(obj)}")

        try:
            valid_data = schema.validate(obj)
        except (SchemaError, SchemaErrors) as exc:
            raise ValueError(str(exc)) from exc

        # When validation is disabled, the accessor can still hold the errors
        # of an earlier validation.
        if is_sql_schema and get_config_context().validation_enabled:
            errors = valid_data.pandera.errors
            if errors:
                raise ValueError(json.dumps(errors, indent=4, default=str))

        return valid_data

    @classmethod
    def _pydantic_validate(cls, obj: Any, field) -> Any:
        """Same as ``pydantic_validate``, for pydantic < v2."""
        if not field.sub_fields:
            raise cls._untyped_error()
        return cls.pydantic_validate(obj, field.sub_fields[0].type_)
