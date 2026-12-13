"""Common typing functionality."""

import copy
import functools
import inspect
import typing
from typing import (  # type: ignore[attr-defined]
    TYPE_CHECKING,
    Any,
    Generic,
    Optional,
    TypeVar,
    Union,
    _GenericAlias,
    get_args,
    get_origin,
    overload,
)

import typing_inspect
from typing_extensions import TypeVarTuple, Unpack

from pandera import dtypes, errors

Bool = dtypes.Bool  #: ``"bool"`` numpy dtype
Date = dtypes.Date  #: ``datetime.date`` object dtype
DateTime = dtypes.DateTime  #: ``"datetime64[ns]"`` numpy dtype
Decimal = dtypes.Decimal  #: ``decimal.Decimal`` object dtype
Timedelta = dtypes.Timedelta  #: ``"timedelta64[ns]"`` numpy dtype
Category = dtypes.Category  #: pandas ``"categorical"`` datatype
Float = dtypes.Float  #: ``"float"`` numpy dtype
Float16 = dtypes.Float16  #: ``"float16"`` numpy dtype
Float32 = dtypes.Float32  #: ``"float32"`` numpy dtype
Float64 = dtypes.Float64  #: ``"float64"`` numpy dtype
Int = dtypes.Int  #: ``"int"`` numpy dtype
Int8 = dtypes.Int8  #: ``"int8"`` numpy dtype
Int16 = dtypes.Int16  #: ``"int16"`` numpy dtype
Int32 = dtypes.Int32  #: ``"int32"`` numpy dtype
Int64 = dtypes.Int64  #: ``"int64"`` numpy dtype
UInt8 = dtypes.UInt8  #: ``"uint8"`` numpy dtype
UInt16 = dtypes.UInt16  #: ``"uint16"`` numpy dtype
UInt32 = dtypes.UInt32  #: ``"uint32"`` numpy dtype
UInt64 = dtypes.UInt64  #: ``"uint64"`` numpy dtype


GenericDtype = TypeVar(  # type: ignore
    "GenericDtype",
    bound=Union[
        bool,
        int,
        str,
        float,
        Bool,
        Date,
        DateTime,
        Decimal,
        Timedelta,
        Category,
        Float,
        Float16,
        Float32,
        Float64,
        Int,
        Int8,
        Int16,
        Int32,
        Int64,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
    ],
)

DataFrameModel = TypeVar("DataFrameModel", bound="DataFrameModel")  # type: ignore
FieldDtype = TypeVar("FieldDtype")
FieldMetadata = TypeVarTuple("FieldMetadata")


if TYPE_CHECKING:
    T = TypeVar("T")  # pragma: no cover
else:
    T = DataFrameModel


__orig_generic_alias_call = copy.copy(_GenericAlias.__call__)


def __patched_generic_alias_call(self, *args, **kwargs):
    """
    Patched implementation of _GenericAlias.__call__ so that validation errors
    can be raised when instantiating an instance of pandera DataFrame generics,
    e.g. DataFrame[A](data).
    """
    if DataFrameBase not in self.__origin__.__bases__:
        return __orig_generic_alias_call(self, *args, **kwargs)

    if not self._inst:
        raise TypeError(
            f"Type {self._name} cannot be instantiated; "
            f"use {self.__origin__.__name__}() instead"
        )
    result = self.__origin__(*args, **kwargs)
    try:
        result.__orig_class__ = self
    # Limit the patched behavior to subset of exception types
    except (
        TypeError,
        errors.SchemaError,
        errors.SchemaErrors,
        errors.SchemaInitError,
        errors.SchemaDefinitionError,
    ):
        raise
    # In python 3.11.9, all exceptions when setting attributes when defining
    # _GenericAlias subclasses are caught and ignored.
    except Exception:
        pass
    return result


_GenericAlias.__call__ = __patched_generic_alias_call


class DataFrameBase(Generic[T]):
    """
    Pandera Dataframe base class for validating dataframes on
    initialization.
    """

    default_dtype: type | None = None

    def _before_schema_validate(self, schema):
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name == "__orig_class__":
            orig_class = value
            class_args = getattr(orig_class, "__args__", None)
            if class_args is not None and any(
                x.__name__ == "DataFrameModel"
                for x in inspect.getmro(class_args[0])
            ):
                schema_model = value.__args__[0]
                schema = schema_model.to_schema()
            else:
                raise TypeError("Could not find DataFrameModel in class args")

            # prevent the double validation problem by preventing checks for
            # dataframes with a defined pandera.schema
            pandera_accessor = getattr(self, "pandera", None)

            if (
                pandera_accessor is None
                or pandera_accessor.schema is None
                or pandera_accessor.schema != schema
            ):
                check_obj = self._before_schema_validate(schema)
                self.__dict__.update(schema.validate(check_obj).__dict__)
                if pandera_accessor is None:
                    pandera_accessor = getattr(self, "pandera")
                pandera_accessor.add_schema(schema)


class SeriesBase(Generic[GenericDtype]):
    """Pandera Series base class to use for all pandas-like APIs."""

    default_dtype: type | None = None

    @overload
    def __get__(self, instance: None, owner: type[Any]) -> str: ...

    @overload
    def __get__(
        self, instance: object, owner: type[Any]
    ) -> "SeriesBase[GenericDtype]": ...

    def __get__(
        self, instance: object | None, owner: type[Any]
    ) -> "str | SeriesBase[GenericDtype]":  # pragma: no cover
        raise AttributeError("Series should resolve to Field-s")


class IndexBase(Generic[GenericDtype]):
    """Representation of pandas.Index, only used for type annotation.

    *new in 0.5.0*
    """

    default_dtype: type | None = None

    @overload
    def __get__(self, instance: None, owner: type[Any]) -> str: ...

    @overload
    def __get__(
        self, instance: object, owner: type[Any]
    ) -> "IndexBase[GenericDtype]": ...

    def __get__(
        self, instance: object | None, owner: type[Any]
    ) -> "str | IndexBase[GenericDtype]":  # pragma: no cover
        raise AttributeError("Indexes should resolve to pa.Index-s")


class FieldType(Generic[FieldDtype, Unpack[FieldMetadata]]):
    """Typing-only descriptor for a :class:`DataFrameModel` field.

    ``FieldType[T]`` describes the dtype consumed by Pandera's runtime model
    parser while modeling class-level access as the field name. A backend
    ``pa.Field(...)`` object may be supplied as additional metadata, or as the
    assigned value of the field.

    The additional type parameters are intentionally variadic so that the
    runtime parser can accept field metadata without requiring a second type
    parameter when no metadata is present.
    """

    def __new__(cls, *args: Any, **kwargs: Any):
        raise TypeError(
            "pandera.typing.FieldType is for type annotations only; use "
            "the backend Field function for runtime metadata"
        )

    @overload
    def __get__(self, instance: None, owner: type[Any]) -> str: ...

    @overload
    def __get__(self, instance: object, owner: type[Any]) -> FieldDtype: ...

    def __get__(
        self, instance: object | None, owner: type[Any]
    ) -> str | FieldDtype:
        raise AttributeError(
            "FieldType should resolve to a DataFrameModel field"
        )


# A failed import is not cached by Python, so each helper below resolves its
# optional base class once. Without the cache, ``check_types`` repeats the
# module search for every annotation on every call when the backend is not
# installed.
@functools.cache
def _xarray_annotation_base() -> type | None:
    """Return the xarray annotation base class, or None if unavailable."""
    try:
        from pandera.typing.xarray import XarrayAnnotationBase
    except ImportError:
        return None
    return XarrayAnnotationBase


# ``pandera.typing.tensordict`` has no third-party imports today, so this
# import does not fail in practice. The helper mirrors the xarray one so both
# lookups stay the same shape if that module gains an optional dependency.
@functools.cache
def _tensordict_annotation_base() -> type | None:
    """Return the TensorDict annotation base class, or None if unavailable."""
    try:
        from pandera.typing.tensordict import TensorDictAnnotationBase
    except ImportError:
        return None
    return TensorDictAnnotationBase


def _is_subclass_of(origin: Any, base: type | None) -> bool:
    """True if ``origin`` is a class derived from ``base``."""
    if origin is None or base is None:
        return False
    try:
        return issubclass(origin, base)
    except TypeError:
        return False


class AnnotationInfo:
    """Captures extra information about an annotation.

    Attributes:
        origin: The non-parameterized generic class.
        args: All generic types for accessing as an iterable.
        arg: The first generic type. ``FieldType`` may have additional
            metadata arguments.
        literal: Whether the annotation is a literal.
        optional: Whether the annotation is optional.
        nullable: Whether the annotation's values are nullable.
        is_optional_field: Whether the field may be absent from the data, i.e.
            whether the annotation has an outer ``| None``.
        is_field: Whether the annotation uses
            ``pandera.typing.FieldType[T]``.
        raw_annotation: The raw annotation.
        metadata: Extra arguments passed to :data:`typing.Annotated` or
            ``FieldType``.
    """

    def __init__(self, raw_annotation: Any) -> None:
        self._parse_annotation(raw_annotation)

    @property
    def is_generic_df(self) -> bool:
        """True if the annotation is a DataFrameBase subclass."""
        try:
            if self.origin is None:
                return False
            return issubclass(self.origin, DataFrameBase)
        except TypeError:
            return False

    @property
    def is_generic_xarray(self) -> bool:
        """True if the annotation is an xarray model container."""
        return _is_subclass_of(self.origin, _xarray_annotation_base())

    @property
    def is_generic_tensordict(self) -> bool:
        """True if the annotation is a TensorDict model container."""
        return _is_subclass_of(self.origin, _tensordict_annotation_base())

    @property
    def is_generic_model(self) -> bool:
        """True if the annotation wraps a pandera model class."""
        return (
            self.is_generic_df
            or self.is_generic_xarray
            or self.is_generic_tensordict
        )

    def _parse_annotation(self, raw_annotation: Any) -> None:
        """Parse key information from annotation.

        :param annotation: A subscripted type.
        :returns: Annotation
        """
        self.raw_annotation = raw_annotation
        self.origin = self.arg = None
        self.is_annotated_type = False
        self.is_optional_field = False
        self.is_field = False
        self.nullable = False

        # An outer ``| None`` always marks optional field presence, e.g.
        # ``int | None``, ``Optional[Series[int]]``, or ``FieldType[int] | None``.
        # Value nullability is expressed by a ``None`` *inside* the dtype
        # position, e.g. ``FieldType[int | None]``, or by
        # ``Field(nullable=True)``.
        is_optional = typing_inspect.is_optional_type(raw_annotation)
        self.optional = is_optional
        self.is_optional_field = is_optional
        if is_optional and typing_inspect.is_union_type(raw_annotation):
            # Unwrap Optional or Union[..., NoneType]
            # get_args -> (pandera.typing.Index[str], <class 'NoneType'>)
            raw_annotation = get_args(raw_annotation)[0]
            self.raw_annotation = raw_annotation

        metadata = getattr(raw_annotation, "__metadata__", None)
        if metadata:
            self.is_annotated_type = True
            raw_annotation = get_args(raw_annotation)[0]

        self.origin = get_origin(raw_annotation)
        # Replace empty tuple returned from get_args by None
        args = get_args(raw_annotation) or None
        self.args = args
        self.arg = (
            args[0]
            if args
            else raw_annotation
            if self.is_annotated_type
            else None
        )

        is_typing_field = (
            raw_annotation is FieldType or self.origin is FieldType
        )
        if metadata and self.arg is not None:
            try:
                inspect.signature(self.arg)
            except (TypeError, ValueError):
                # Preserve the historical behavior for arbitrary Annotated
                # metadata that is not a dtype constructor argument.
                if not is_typing_field:
                    metadata = None

        if not metadata and (
            nested_metadata := getattr(self.arg, "__metadata__", None)
        ):
            metadata = nested_metadata
            self.arg = get_args(self.arg)[0]

        self.metadata = metadata

        if is_typing_field:
            self.is_field = True
            field_args = get_args(raw_annotation)
            field_dtype = field_args[0] if field_args else None
            field_metadata = field_args[1:]
            self.metadata = tuple(self.metadata or ()) + field_metadata or None
            if typing_inspect.is_optional_type(
                field_dtype
            ) and typing_inspect.is_union_type(field_dtype):
                self.nullable = True
                field_dtype = get_args(field_dtype)[0]

            raw_annotation = field_dtype
            self.raw_annotation = raw_annotation
            self.origin = get_origin(raw_annotation)
            self.args = get_args(raw_annotation) or None
            self.arg = (
                self.args[0]
                if self.args
                else raw_annotation
                if raw_annotation is not None
                else None
            )

        if typing_inspect.is_optional_type(
            raw_annotation
        ) and typing_inspect.is_union_type(raw_annotation):
            self.nullable = True
            raw_annotation = get_args(raw_annotation)[0]
            self.raw_annotation = raw_annotation

        self.literal = get_origin(self.arg) is typing.Literal

        if self.literal:
            # Keep the whole ``Literal[...]`` as the dtype argument. Replacing
            # it with its first value used to hand that value to the dtype
            # engine, which either raised an opaque ``TypeError`` or — when the
            # value happened to name a dtype, e.g. ``Literal["int64", ...]`` —
            # silently typed the column and discarded the option set.
            pass
        elif self.origin is None and self.metadata is None:
            if isinstance(raw_annotation, type) and issubclass(
                raw_annotation, SeriesBase
            ):
                # handle case where the provided annotation is just a pandera Series generic.
                self.arg = Any
            else:
                # otherwise assume that the annotation is the data type itself.
                self.arg = raw_annotation
        self.default_dtype = getattr(raw_annotation, "default_dtype", None)
