"""Core pandas dataframe container specification."""

import os
import sys
import types
import warnings
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
    overload,
)

import pandas as pd

if sys.version_info < (3, 11):
    from typing_extensions import Self
else:
    from typing import Self

from pandera.api.dataframe.container import DataFrameSchema as _DataFrameSchema
from pandera.api.pandas.types import PandasDtypeInputTypes, is_table_or_field
from pandera.config import get_config_context
from pandera.engines import pandas_engine
from pandera.errors import BackendNotFoundError
from pandera.import_utils import strategy_import_error


def _annotation_allows_none(annotation: Any) -> bool:
    """Return True if a type annotation permits ``None``."""
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]

    if annotation is type(None):
        return True

    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return any(
            _annotation_allows_none(arg) for arg in get_args(annotation)
        )
    if origin is Literal:
        return any(arg is None for arg in get_args(annotation))
    return False


def _get_pydantic_field(model_type: Any, column_name: str) -> Any:
    """Return the Pydantic field matching a serialized column name."""
    model_fields = getattr(model_type, "model_fields", None)
    if model_fields is not None:
        # Pydantic v2: follow PydanticModel.column_names resolution order
        for field_name, field_info in model_fields.items():
            serialized_name = (
                getattr(field_info, "serialization_alias", None)
                or field_info.alias
                or field_name
            )
            if serialized_name == column_name:
                return field_info
        return None

    v1_fields = getattr(model_type, "__fields__", None)
    if v1_fields is not None:
        for field_name, field_info in v1_fields.items():
            if (field_info.alias or field_name) == column_name:
                return field_info
    return None


class DataFrameSchema(_DataFrameSchema[pd.DataFrame]):
    """A lightweight pandas DataFrame validator."""

    def __init__(
        self,
        columns=None,
        checks=None,
        parsers=None,
        parser_source=None,
        index=None,
        dtype=None,
        coerce: bool = False,
        strict=False,
        name=None,
        ordered: bool = False,
        unique=None,
        report_duplicates="all",
        unique_column_names: bool = False,
        add_missing_columns: bool = False,
        on_missing_columns: str | None = None,
        title=None,
        description=None,
        metadata=None,
        drop_invalid_rows: bool = False,
    ) -> None:
        super().__init__(
            columns=columns,
            checks=checks,
            parsers=parsers,
            parser_source=parser_source,
            index=index,
            dtype=dtype,
            coerce=coerce,
            strict=strict,
            name=name,
            ordered=ordered,
            unique=unique,
            report_duplicates=report_duplicates,
            unique_column_names=unique_column_names,
            add_missing_columns=add_missing_columns,
            on_missing_columns=on_missing_columns,
            title=title,
            description=description,
            metadata=metadata,
            drop_invalid_rows=drop_invalid_rows,
        )
        if not self.columns and isinstance(
            self.dtype, pandas_engine.PydanticModel
        ):
            self.columns = {
                name: self._build_pydantic_column(name)
                for name in self.dtype.column_names
            }

    def _build_pydantic_column(self, name: str):
        from pandera.api.pandas.components import Column

        # Determine whether the pydantic field allows None so the generated
        # column permits null values. A field is nullable when its annotation
        # includes None (e.g. ``int | None``, ``Optional[int]``,
        # ``Annotated[int | None, ...]``), when Pydantic v1 sets
        # ``allow_none``, or when an optional field has a default of None.
        nullable = False
        model_type = self.dtype.type
        try:
            field_info = _get_pydantic_field(model_type, name)
            if field_info is not None:
                annotation = getattr(field_info, "annotation", None)
                if annotation is None:
                    annotation = getattr(field_info, "outer_type_", None)
                if annotation is not None and _annotation_allows_none(
                    annotation
                ):
                    nullable = True
                elif getattr(field_info, "allow_none", False):
                    nullable = True
                else:
                    # Also treat fields with a None default as nullable.
                    # Pydantic v1 reports required fields as ``default=None``,
                    # so only consider the default when the field itself is
                    # optional.
                    is_required = (
                        field_info.is_required()
                        if hasattr(field_info, "is_required")
                        else bool(getattr(field_info, "required", False))
                    )
                    if (
                        not is_required
                        and getattr(field_info, "default", ...) is None
                    ):
                        nullable = True
        except Exception:
            pass

        return Column(None, name=name, nullable=nullable)

    @_DataFrameSchema.dtype.setter  # type: ignore[attr-defined]
    def dtype(self, value: PandasDtypeInputTypes) -> None:
        """Set the dtype property."""
        self._dtype = pandas_engine.Engine.dtype(value) if value else None

    def validate(
        self,
        check_obj: pd.DataFrame,
        head: int | None = None,
        tail: int | None = None,
        sample: int | None = None,
        random_state: int | None = None,
        lazy: bool = False,
        inplace: bool = False,
    ) -> pd.DataFrame:
        """Validate a DataFrame based on the schema specification.

        :param pd.DataFrame check_obj: the dataframe to be validated.
        :param head: validate the first n rows. Rows overlapping with `tail` or
            `sample` are de-duplicated.
        :param tail: validate the last n rows. Rows overlapping with `head` or
            `sample` are de-duplicated.
        :param sample: validate a random sample of n rows. Rows overlapping
            with `head` or `tail` are de-duplicated.
        :param random_state: random seed for the ``sample`` argument.
        :param lazy: if True, lazily evaluates dataframe against all validation
            checks and raises a ``SchemaErrors``. Otherwise, raise
            ``SchemaError`` as soon as one occurs.
        :param inplace: if True, applies coercion to the object of validation,
            otherwise creates a copy of the data. Passing ``inplace=True``
            together with ``strict="filter"`` is deprecated and raises a
            ``FutureWarning``, since column filtering does not mutate the
            input object in place; use the returned ``DataFrame`` instead.
        :returns: validated ``DataFrame``

        :raises SchemaError: when ``DataFrame`` violates built-in or custom
            checks.

        :example:

        Calling ``schema.validate`` returns the dataframe.

        >>> import pandas as pd
        >>> import pandera.pandas as pa
        >>>
        >>> df = pd.DataFrame({
        ...     "probability": [0.1, 0.4, 0.52, 0.23, 0.8, 0.76],
        ...     "category": ["dog", "dog", "cat", "duck", "dog", "dog"]
        ... })
        >>>
        >>> schema_withchecks = pa.DataFrameSchema({
        ...     "probability": pa.Column(
        ...         float, pa.Check(lambda s: (s >= 0) & (s <= 1))),
        ...
        ...     # check that the "category" column contains a few discrete
        ...     # values, and the majority of the entries are dogs.
        ...     "category": pa.Column(
        ...         str, [
        ...             pa.Check(lambda s: s.isin(["dog", "cat", "duck"])),
        ...             pa.Check(lambda s: (s == "dog").mean() > 0.5),
        ...         ]),
        ... })
        >>>
        >>> schema_withchecks.validate(df)[["probability", "category"]]
           probability category
        0         0.10      dog
        1         0.40      dog
        2         0.52      cat
        3         0.23     duck
        4         0.80      dog
        5         0.76      dog
        """
        if not get_config_context().validation_enabled:
            return check_obj

        # Fail early with an informative error for non-dataframe inputs.
        # Without this guard, backend dispatch raises an opaque
        # ``BackendNotFoundError`` (or ``AttributeError``) instead of clearly
        # communicating that a dataframe-like object was expected. This mirrors
        # the ``is_field`` guard in ``SeriesSchema.validate``. Field-like
        # objects (e.g. ``pd.Series``) are permitted here because
        # ``MultiIndex`` (a ``DataFrameSchema`` subclass) reuses this method to
        # validate the index of a ``SeriesSchema``.
        if not is_table_or_field(check_obj):
            raise TypeError(f"expected pd.DataFrame, got {type(check_obj)}")

        # NOTE: Move this into its own schema-backend variant. This is where
        # the benefits of separating the schema spec from the backend
        # implementation comes in.

        if hasattr(check_obj, "dask"):
            # special case for dask dataframes

            from pandera.accessors import dask_accessor

            if inplace:
                check_obj = check_obj.pandera.add_schema(self)
            else:
                check_obj = check_obj.copy()

            check_obj = check_obj.map_partitions(  # type: ignore [operator]
                self._validate,
                head=head,
                tail=tail,
                sample=sample,
                random_state=random_state,
                lazy=lazy,
                inplace=inplace,
                meta=check_obj,
            )
            return check_obj.pandera.add_schema(self)

        return self._validate(
            check_obj=check_obj,
            head=head,
            tail=tail,
            sample=sample,
            random_state=random_state,
            lazy=lazy,
            inplace=inplace,
        )

    def _validate(
        self,
        check_obj: pd.DataFrame,
        head: int | None = None,
        tail: int | None = None,
        sample: int | None = None,
        random_state: int | None = None,
        lazy: bool = False,
        inplace: bool = False,
    ) -> pd.DataFrame:
        return self.get_backend(check_obj).validate(
            check_obj,
            schema=self,
            head=head,
            tail=tail,
            sample=sample,
            random_state=random_state,
            lazy=lazy,
            inplace=inplace,
        )

    @staticmethod
    def register_default_backends(check_obj_cls: type):
        from pandera.backends.pandas.register import register_pandas_backends
        from pandera.config import CONFIG

        use_narwhals_backend = CONFIG.use_narwhals_backend

        _cls = check_obj_cls
        try:
            register_pandas_backends(
                f"{_cls.__module__}.{_cls.__name__}",
                use_narwhals_backend=use_narwhals_backend,
            )
        except BackendNotFoundError:
            for base_cls in _cls.__bases__:
                base_cls_name = f"{base_cls.__module__}.{base_cls.__name__}"
                try:
                    register_pandas_backends(
                        base_cls_name,
                        use_narwhals_backend=use_narwhals_backend,
                    )
                except BackendNotFoundError:
                    pass

    ###########################
    # Schema Strategy Methods #
    ###########################

    @strategy_import_error
    def strategy(
        self,
        *,
        size: int | None = None,
        n_regex_columns: int = 1,
        synthesis_backend: str | None = None,
        seed: int | None = None,
    ):
        """Create a ``hypothesis`` strategy for generating a DataFrame.

        :param size: number of elements to generate
        :param n_regex_columns: number of regex columns to generate.
        :param synthesis_backend: optional data-synthesis backend name (e.g.
            ``"faker"``); ``None`` uses :attr:`config.synthesis_backend`
            (itself ``None`` by default → pure-hypothesis behavior).
        :param seed: deterministic seed for realistic backends.
        :returns: a strategy that generates pandas DataFrame objects.
        """
        import pandera.strategies.pandas_strategies as st

        if synthesis_backend is None:
            synthesis_backend = get_config_context().synthesis_backend

        self.register_default_backends(pd.DataFrame)

        return st.dataframe_strategy(
            self.dtype,
            columns=self.columns,
            checks=self.checks,
            unique=self.unique,
            index=self.index,
            size=size,
            n_regex_columns=n_regex_columns,
            synthesis_backend=synthesis_backend,
            seed=seed,
        )

    def example(
        self,
        size: int | None = None,
        n_regex_columns: int = 1,
        synthesis_backend: str | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Generate an example of a particular size.

        :param size: number of elements in the generated DataFrame.
        :param synthesis_backend: optional data-synthesis backend name;
            ``None`` uses the default (pure-hypothesis) path.
        :param seed: deterministic seed for realistic backends.
        :returns: pandas DataFrame object.
        """

        import hypothesis

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                category=hypothesis.errors.NonInteractiveExampleWarning,
            )
            return self.strategy(
                size=size,
                n_regex_columns=n_regex_columns,
                synthesis_backend=synthesis_backend,
                seed=seed,
            ).example()

    #####################
    # Schema IO Methods #
    #####################

    def to_script(
        self,
        fp: str | Path | None = None,
        *,
        minimal: bool = True,
        script_type: Literal["schema", "model"] = "schema",
    ) -> str | None:
        """Write :class:`DataFrameSchema` or a model script via ``pandas_io``."""
        from pandera.io import pandas_io

        return pandas_io.to_script(
            self, fp, minimal=minimal, script_type=script_type
        )

    @classmethod
    def from_yaml(cls, yaml_schema) -> Self:
        """Load schema from YAML (see :mod:`pandera.io.pandas_io`)."""
        from pandera.io import pandas_io

        return pandas_io.from_yaml(yaml_schema)

    def to_yaml(
        self,
        stream: os.PathLike | None = None,
        dataframe_library: str | None = None,
        *,
        minimal: bool = True,
    ) -> str | None:
        """Write schema to YAML (see :mod:`pandera.io.pandas_io`)."""
        from pandera.io import pandas_io

        return pandas_io.to_yaml(
            self,
            stream=stream,
            dataframe_library=dataframe_library,
            minimal=minimal,
        )

    @classmethod
    def from_json(cls, source) -> Self:
        """Load schema from JSON (see :mod:`pandera.io.pandas_io`)."""
        from pandera.io import pandas_io

        return pandas_io.from_json(source)

    @overload
    def to_json(
        self,
        target: None = None,
        dataframe_library: str | None = None,
        *,
        minimal: bool = True,
        **kwargs,
    ) -> str:  # pragma: no cover
        ...

    @overload
    def to_json(
        self,
        target: os.PathLike,
        dataframe_library: str | None = None,
        *,
        minimal: bool = True,
        **kwargs,
    ) -> None:  # pragma: no cover
        ...

    def to_json(
        self,
        target: os.PathLike | None = None,
        dataframe_library: str | None = None,
        *,
        minimal: bool = True,
        **kwargs,
    ) -> str | None:
        """Write schema to JSON (see :mod:`pandera.io.pandas_io`)."""
        from pandera.io import pandas_io

        return pandas_io.to_json(
            self,
            target,
            dataframe_library=dataframe_library,
            minimal=minimal,
            **kwargs,
        )
