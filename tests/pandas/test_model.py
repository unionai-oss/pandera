"""Tests schema creation and validation from type annotations."""

import os
import re
import runpy
import warnings
from collections.abc import Iterable
from copy import deepcopy
from enum import Enum
from typing import Annotated, Any, Generic, Optional, TypeVar
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal

import pandera.api.dataframe.model as dataframe_model
import pandera.api.extensions as pax
import pandera.pandas as pa
from pandera.api.base.model import MetaModel
from pandera.errors import SchemaError, SchemaInitError, SchemaWarning
from pandera.typing import DataFrame, FieldType, Index, Series, String
from pandera.typing import pandas as pandas_typing


def test_idempotent_magics() -> None:
    """
    Test that various dunderscore descriptors do not require additional
    initialization
    """

    class Model(pa.DataFrameModel):
        a: Series[int]
        b: Series[str]
        c: Series[Any]
        idx: Index[str]

        # parsers at the column level
        @pa.parser("a")
        def sqrt(cls, series):
            return series.transform("sqrt")

        @pa.check("a")
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Model
            return series < 100

        # DataFrame-level check, used to populate __root_checks__
        @pa.dataframe_check
        @classmethod
        def root_check_test(cls, df: pd.DataFrame) -> Iterable[bool]:
            return df["a"] >= 0

        # DataFrame-level parser, used to populate __root_parsers__
        @pa.dataframe_parser
        @classmethod
        def root_parser_test(cls, df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            df["a"] = df["a"].abs()
            return df

    # NEW: __fields__ is populated without the need to run .to_schema()
    assert Model.__fields__.keys() == {"a", "b", "c", "idx"}
    assert Model.__schema__.name == "Model"
    assert Model.__checks__["a"]
    assert Model.__parsers__["a"]

    assert Model.__root_checks__[0].name == "root_check_test"
    assert Model.__root_parsers__[0].name == "root_parser_test"


def test_to_schema_and_validate() -> None:
    """
    Test that DataFrameModel.to_schema() can produce the correct schema and
    can validate dataframe objects.
    """

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[str]
        c: Series[Any]
        idx: Index[str]

    expected = pa.DataFrameSchema(
        name="Schema",
        columns={"a": pa.Column(int), "b": pa.Column(str), "c": pa.Column()},
        index=pa.Index(str),
    )
    expected_legacy = deepcopy(expected)
    expected_legacy.name = "SchemaLegacy"

    assert expected == Schema.to_schema()

    Schema(pd.DataFrame({"a": [1], "b": ["foo"], "c": [3.4]}, index=["1"]))
    with pytest.raises(pa.errors.SchemaError):
        Schema(pd.DataFrame({"a": [1]}))


def test_schema_with_bare_types():
    """
    Test that DataFrameModel can be defined without the Series/Index generics.
    """

    class Model(pa.DataFrameModel):
        a: int
        b: str
        c: Any
        d: float

    expected = pa.DataFrameSchema(
        name="Model",
        columns={
            "a": pa.Column(int),
            "b": pa.Column(str),
            "c": pa.Column(),
            "d": pa.Column(float),
        },
    )

    assert expected == Model.to_schema()


def test_field_type_presence_and_nullability() -> None:
    """Test the ``FieldType`` presence and nullability contract."""

    class Model(pa.DataFrameModel):
        required: int
        nullable_values: FieldType[int | None]  # type: ignore[valid-type]
        optional_presence: FieldType[int] | None
        legacy_optional_presence: int | None
        explicit_nullable: int = pa.Field(nullable=True)
        explicit_required: FieldType[int] | None = pa.Field(required=True)
        aliased: str = pa.Field(alias="renamed")

    schema = Model.to_schema()

    assert schema.columns["required"].dtype == pa.Column(int).dtype
    assert schema.columns["required"].required
    assert not schema.columns["required"].nullable

    assert schema.columns["nullable_values"].dtype == pa.Column(int).dtype
    assert schema.columns["nullable_values"].required
    assert schema.columns["nullable_values"].nullable

    assert not schema.columns["optional_presence"].required
    assert not schema.columns["optional_presence"].nullable

    # a bare ``T | None`` annotation keeps its historical meaning: the column
    # may be absent, and its values are non-nullable unless stated otherwise.
    # See https://github.com/unionai-oss/pandera/issues/2457
    assert not schema.columns["legacy_optional_presence"].required
    assert not schema.columns["legacy_optional_presence"].nullable

    assert schema.columns["explicit_nullable"].nullable
    assert schema.columns["explicit_required"].required
    assert Model.aliased == "renamed"
    for name in (
        Model.required,
        Model.nullable_values,
        Model.optional_presence,
    ):
        assert isinstance(name, str)


def test_field_type_contract() -> None:
    """The typing-only field marker composes with runtime field metadata."""

    class Model(pa.DataFrameModel):
        checked: FieldType[  # type: ignore[valid-type]
            int,
            pa.Field(
                alias="renamed",
                description="checked field",
                metadata={"source": "typing-field"},
                title="Checked",
                unique=True,
                gt=0,
            ),
        ]
        nullable: FieldType[int | None, pa.Field()]  # type: ignore[valid-type]
        optional: FieldType[str] | None
        required_override: FieldType[int] | None = pa.Field(required=True)
        assigned: FieldType[int] = pa.Field(description="assigned")

    schema = Model.to_schema()
    checked = schema.columns["renamed"]
    assert checked.required
    assert not checked.nullable
    assert checked.description == "checked field"
    assert checked.metadata == {"source": "typing-field"}
    assert checked.title == "Checked"
    assert checked.unique
    assert checked.checks
    assert schema.columns["nullable"].required
    assert schema.columns["nullable"].nullable
    assert not schema.columns["optional"].required
    assert schema.columns["required_override"].required
    assert schema.columns["assigned"].description == "assigned"
    assert Model.checked == "renamed"

    valid = pd.DataFrame(
        {
            "renamed": [1],
            "nullable": pd.Series([1, None], dtype="Int64").iloc[:1],
            "required_override": [3],
            "assigned": [2],
        }
    )
    Model.validate(valid)
    with pytest.raises(SchemaError):
        Model.validate(valid.assign(renamed=[0]))


def test_field_type_metadata_with_postponed_annotation() -> None:
    """Embedded metadata survives annotations evaluated after class creation."""

    class Model(pa.DataFrameModel):
        # Static checkers reject value expressions inside type arguments; this
        # test intentionally exercises postponed runtime evaluation.
        embedded: "FieldType[int, pa.Field(description='embedded')]"  # type: ignore[valid-type]

    assert Model.to_schema().columns["embedded"].description == "embedded"


def test_field_type_metadata_with_unresolved_annotation() -> None:
    """Install fields when postponed annotation evaluation is unavailable."""
    get_annotations = dataframe_model.inspect.get_annotations

    def unresolved_annotations(
        cls: type, *, eval_str: bool = False
    ) -> dict[str, object]:
        if eval_str:
            raise NameError("unresolved annotation")
        return get_annotations(cls, eval_str=eval_str)

    with patch.object(
        dataframe_model.inspect,
        "get_annotations",
        unresolved_annotations,
    ):

        class Model(pa.DataFrameModel):
            value: FieldType[int]

    assert Model.to_schema().columns["value"].dtype == pa.Column(int).dtype


def test_field_type_annotated_metadata() -> None:
    """FieldType remains compatible with embedded Annotated metadata."""

    class Model(pa.DataFrameModel):
        value: Annotated[FieldType[int], pa.Field(description="annotated")]

    assert Model.to_schema().columns["value"].description == "annotated"


def test_field_type_requires_a_dtype_parameter() -> None:
    """The typing-only marker cannot be used as an unparameterized dtype."""

    with pytest.raises(TypeError):
        FieldType()

    class DescriptorField(FieldType[int]):
        pass

    descriptor = object.__new__(DescriptorField)
    with pytest.raises(AttributeError, match="should resolve"):
        descriptor.__get__(None, pa.DataFrameModel)

    class Invalid(pa.DataFrameModel):
        value: FieldType

    with pytest.raises(SchemaInitError, match="must be parameterized"):
        Invalid.to_schema()


def test_field_type_metadata_and_inheritance() -> None:
    """Test ``FieldType`` metadata and inherited fields."""

    class Parent(pa.DataFrameModel):
        inherited: FieldType[  # type: ignore[valid-type]
            int, pa.Field(description="inherited")
        ]
        overridden: FieldType[  # type: ignore[valid-type]
            int, pa.Field(description="parent")
        ]

    class Child(Parent):
        overridden: FieldType[  # type: ignore[valid-type]
            int, pa.Field(description="overridden")
        ]
        annotated: FieldType[  # type: ignore[valid-type]
            str, pa.Field(alias="annotated_name", title="Annotated")
        ]
        optional: FieldType[  # type: ignore[valid-type]
            int, pa.Field(description="optional", required=False)
        ]

    schema = Child.to_schema()
    assert schema.columns["inherited"].description == "inherited"
    assert schema.columns["overridden"].description == "overridden"
    assert schema.columns["annotated_name"].title == "Annotated"
    assert schema.columns["optional"].description == "optional"
    assert not schema.columns["optional"].required
    assert Child.inherited == "inherited"
    assert Child.annotated == "annotated_name"


def test_index_field_nullable_override() -> None:
    """Explicit index nullability is passed to the runtime schema."""

    class Model(pa.DataFrameModel):
        index: Index[int] = pa.Field(nullable=True)

    assert Model.to_schema().index.nullable


def test_nullable_annotation_coercion() -> None:
    """Inferred nullability must also guide pandas dtype coercion."""

    class Model(pa.DataFrameModel):
        value: FieldType[int | None] = pa.Field(coerce=True)  # type: ignore[valid-type]

    validated = Model.validate(pd.DataFrame({"value": [1, None]}))
    assert validated["value"].isna().sum() == 1


def test_empty_schema() -> None:
    """Test that DataFrameModel supports empty schemas."""

    empty_schema = pa.DataFrameSchema(name="EmptySchema")

    class EmptySchema(pa.DataFrameModel):
        pass

    assert empty_schema == EmptySchema.to_schema()

    class Schema(pa.DataFrameModel):
        a: Series[int]

    class EmptySubSchema(Schema):
        pass

    empty_sub_schema = pa.DataFrameSchema(
        name="EmptySubSchema",
        columns={"a": pa.Column(int)},
    )
    assert empty_sub_schema == EmptySubSchema.to_schema()

    empty_parent_schema = pa.DataFrameSchema(
        name="EmptyParentSchema",
        columns={"a": pa.Column(int)},
    )

    class EmptyParentSchema(EmptySchema):
        a: Series[int]

    assert empty_parent_schema == EmptyParentSchema.to_schema()


def test_invalid_annotations() -> None:
    """Test that DataFrameModel.to_schema() fails if annotations or types are not
    recognized.
    """

    class Missing(pa.DataFrameModel):
        a = pa.Field()
        b: Series[int]
        c = pa.Field()
        _d = 0

    err_msg = re.escape("Found missing annotations: ['a', 'c']")
    with pytest.raises(pa.errors.SchemaInitError, match=err_msg):
        Missing.to_schema()

    class DummyType:
        pass

    class Invalid(pa.DataFrameModel):
        a: DummyType

    with pytest.raises(
        TypeError,
        match="dtype '<class '.*DummyType'>' not understood",
    ):
        Invalid.to_schema()

    class InvalidDtype(pa.DataFrameModel):
        d: Series[DummyType]  # type: ignore

    with pytest.raises(
        TypeError, match="dtype '<class '.*DummyType'>' not understood"
    ):
        InvalidDtype.to_schema()


def test_enum_annotation_as_category() -> None:
    """Test that using an Enum directly as a column annotation is treated as a
    categorical column with categories equal to the enum members (issue #2052).
    """

    class Status(str, Enum):
        B = "b"
        A = "a"

    class DfSchema(pa.DataFrameModel):
        name: str
        status: Status = pa.Field()

    schema = DfSchema.to_schema()
    column = schema.columns["status"]
    assert str(column.dtype) == "category"
    assert tuple(column.dtype.categories) == tuple(Status)

    df = pd.DataFrame(
        {"name": ["foo", "bar", "baz"], "status": ["a", "b", "a"]}
    )
    df["status"] = df["status"].astype("category")
    DfSchema.validate(df)

    invalid = pd.DataFrame({"name": ["foo"], "status": ["c"]})
    invalid["status"] = invalid["status"].astype("category")
    with pytest.raises(pa.errors.SchemaError):
        DfSchema.validate(invalid)


def test_optional_column() -> None:
    """Test that optional columns are not required."""

    class Schema(pa.DataFrameModel):
        a: Series[str] | None
        b: Series[str] | None = pa.Field(eq="b")
        c: Series[String] | None  # test pandera.typing alias
        d: Series[list[int]] | None

    schema = Schema.to_schema()
    assert not schema.columns["a"].required
    assert not schema.columns["b"].required
    assert not schema.columns["c"].required
    assert not schema.columns["d"].required


def test_optional_bare_dtype_column() -> None:
    """Bare ``T | None`` annotations declare an optional column.

    Regression test for https://github.com/unionai-oss/pandera/issues/2457
    """

    class Schema(pa.DataFrameModel):
        a: int
        b: int | None
        c: Optional[str]  # noqa: UP045
        d: Annotated[int, pa.Field(gt=0)] | None
        e: int | None = pa.Field(required=True)

    schema = Schema.to_schema()
    assert schema.columns["a"].required
    for name in ("b", "c", "d"):
        assert not schema.columns[name].required
        assert not schema.columns[name].nullable
    assert schema.columns["e"].required

    Schema.validate(pd.DataFrame({"a": [1], "e": [1]}))


def test_optional_column_with_typing_module_alias() -> None:
    """Test optional column annotations with pandera.typing.pandas alias."""

    class Schema(pa.DataFrameModel):
        size: pandas_typing.Series[int]
        label: pandas_typing.Series[str]
        note: pandas_typing.Series[str] | None

    schema = Schema.to_schema()
    assert not schema.columns["note"].required


def test_optional_index() -> None:
    """Test that optional indices are not required."""

    class Schema(pa.DataFrameModel):
        idx: Index[str] | None

    class SchemaWithAliasDtype(pa.DataFrameModel):
        idx: Index[String] | None  # test pandera.typing alias

    for model in (Schema, SchemaWithAliasDtype):
        with pytest.raises(
            pa.errors.SchemaInitError, match="Index 'idx' cannot be Optional."
        ):
            model.to_schema()  # type: ignore[attr-defined]


def test_empty_dtype() -> None:
    expected = pa.DataFrameSchema(
        name="EmptyDtypeSchema",
        columns={"empty_column": pa.Column()},
    )

    class EmptyDtypeSchema(pa.DataFrameModel):
        empty_column: pa.typing.Series

    assert EmptyDtypeSchema.to_schema() == expected


def test_dataframemodel_with_fields() -> None:
    """Test that Fields are translated in the schema."""

    class Schema(pa.DataFrameModel):
        a: Series[int] = pa.Field(eq=9, ne=0)
        b: Series[str]
        idx: Index[str] = pa.Field(str_length={"min_value": 1})

    actual = Schema.to_schema()
    expected = pa.DataFrameSchema(
        name="Schema",
        columns={
            "a": pa.Column(
                int, checks=[pa.Check.equal_to(9), pa.Check.not_equal_to(0)]
            ),
            "b": pa.Column(str),
        },
        index=pa.Index(str, pa.Check.str_length(min_value=1)),
    )

    assert actual == expected


def test_invalid_field() -> None:
    class Schema(pa.DataFrameModel):
        a: Series[int] = 0  # type: ignore[assignment]  # mypy identifies the wrong usage correctly

    with pytest.raises(
        pa.errors.SchemaInitError, match="'a' can only be assigned a 'Field'"
    ):
        Schema.to_schema()


def test_multiindex() -> None:
    """Test that multiple Index annotations create a MultiIndex."""

    class Schema(pa.DataFrameModel):
        a: Index[int] = pa.Field(gt=0)
        b: Index[str]

    expected = pa.DataFrameSchema(
        name="Schema",
        index=pa.MultiIndex(
            [
                pa.Index(int, name="a", checks=pa.Check.gt(0)),
                pa.Index(str, name="b"),
            ]
        ),
    )
    assert expected == Schema.to_schema()


def test_column_check_name() -> None:
    """Test that column name is mandatory."""

    class Schema(pa.DataFrameModel):
        a: Series[int] = pa.Field(check_name=False)

    with pytest.raises(pa.errors.SchemaInitError):
        Schema.to_schema()


def test_single_index_check_name() -> None:
    """Test single index name."""
    df = pd.DataFrame(index=pd.Index(["cat", "dog"], name="animal"))

    class DefaultSchema(pa.DataFrameModel):
        a: Index[str]

    assert isinstance(DefaultSchema.validate(df), pd.DataFrame)

    class DefaultFieldSchema(pa.DataFrameModel):
        a: Index[str] = pa.Field(check_name=None)

    assert isinstance(DefaultFieldSchema.validate(df), pd.DataFrame)

    class NotCheckNameSchema(pa.DataFrameModel):
        a: Index[str] = pa.Field(check_name=False)

    assert isinstance(NotCheckNameSchema.validate(df), pd.DataFrame)

    class SchemaNamedIndex(pa.DataFrameModel):
        a: Index[str] = pa.Field(check_name=True)

    err_msg = "name 'a', found 'animal'"
    with pytest.raises(pa.errors.SchemaError, match=err_msg):
        SchemaNamedIndex.validate(df)


def test_multiindex_check_name() -> None:
    """Test a MultiIndex name."""

    df = pd.DataFrame(
        index=pd.MultiIndex.from_arrays(
            [["foo", "bar"], [0, 1]], names=["a", "b"]
        )
    )

    class DefaultSchema(pa.DataFrameModel):
        a: Index[str]
        b: Index[int]

    assert isinstance(DefaultSchema.validate(df), pd.DataFrame)

    class CheckNameSchema(pa.DataFrameModel):
        a: Index[str] = pa.Field(check_name=True)
        b: Index[int] = pa.Field(check_name=True)

    assert isinstance(CheckNameSchema.validate(df), pd.DataFrame)

    class NotCheckNameSchema(pa.DataFrameModel):
        a: Index[str] = pa.Field(check_name=False)
        b: Index[int] = pa.Field(check_name=False)

    df = pd.DataFrame(
        index=pd.MultiIndex.from_arrays([["foo", "bar"], [0, 1]])
    )
    assert isinstance(NotCheckNameSchema.validate(df), pd.DataFrame)


def test_multiindex_check_has_context() -> None:
    """Test that checks on MultiIndex levels can access the level by name."""

    class MultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]

        @pa.check("level_b")
        def check_groupby_access(cls, level_b_values: Series) -> bool:
            grouped = level_b_values.groupby("level_b").size()
            return len(grouped) > 0

    # Create test data with MultiIndex
    df = pd.DataFrame(
        index=pd.MultiIndex.from_arrays(
            [["foo", "bar", "baz"], [1, 2, 3]], names=["level_a", "level_b"]
        )
    )

    # This should pass without raising KeyError("level_b")
    validated_df = MultiIndexSchema.validate(df)
    assert isinstance(validated_df, pd.DataFrame)
    assert len(validated_df) == 3


def test_check_validate_method() -> None:
    """Test validate method on valid data."""

    class Schema(pa.DataFrameModel):
        a: Series[int]

        @pa.check("a")
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Schema
            return series < 100

    df = pd.DataFrame({"a": [99]})
    assert isinstance(Schema.validate(df, lazy=True), pd.DataFrame)


def test_check_validate_method_field() -> None:
    """Test validate method on valid data."""

    class Schema(pa.DataFrameModel):
        a: Series[int] = pa.Field()
        b: Series[int]

        @pa.check(a)
        def int_column_lt_200(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Schema
            return series < 200

        @pa.check(a, "b")
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Schema
            return series < 100

    df = pd.DataFrame({"a": [99], "b": [99]})
    assert isinstance(Schema.validate(df, lazy=True), pd.DataFrame)


def test_check_validate_method_aliased_field() -> None:
    """Test validate method on valid data."""

    class Schema(pa.DataFrameModel):
        a: Series[int] = pa.Field(alias=2020, gt=50)

        @pa.check(a)
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Schema
            return series < 100

    df = pd.DataFrame({2020: [99]})
    assert len(Schema.to_schema().columns[2020].checks) == 2
    assert isinstance(Schema.validate(df, lazy=True), pd.DataFrame)


def test_check_single_column() -> None:
    """Test the behaviour of a check on a single column."""

    class Schema(pa.DataFrameModel):
        a: Series[int]

        @pa.check("a")
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            assert cls is Schema
            return series < 100

    df = pd.DataFrame({"a": [101]})
    schema = Schema.to_schema()
    err_msg = r"int_column_lt_100"
    with pytest.raises(pa.errors.SchemaErrors, match=err_msg):
        schema.validate(df, lazy=True)


def test_check_single_index() -> None:
    """Test the behaviour of a check on a single index."""

    class Schema(pa.DataFrameModel):
        a: Index[str]

        @pa.check("a")
        def not_dog(cls, idx: pd.Index) -> Iterable[bool]:
            assert cls is Schema
            return ~idx.str.contains("dog")

    df = pd.DataFrame(index=["cat", "dog"])
    err_msg = r"Check not_dog"
    with pytest.raises(pa.errors.SchemaErrors, match=err_msg):
        Schema.validate(df, lazy=True)


def test_field_and_check() -> None:
    """Test the combination of a field and a check on the same column."""

    class Schema(pa.DataFrameModel):
        a: Series[int] = pa.Field(eq=1)

        @pa.check("a")
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

    schema = Schema.to_schema()
    assert len(schema.columns["a"].checks) == 2


def test_check_non_existing() -> None:
    """Test a check on a non-existing column."""

    class Schema(pa.DataFrameModel):
        a: Series[int]

        @pa.check("nope")
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

    err_msg = (
        "Check int_column_lt_100 is assigned to a non-existing field 'nope'"
    )
    with pytest.raises(pa.errors.SchemaInitError, match=err_msg):
        Schema.to_schema()


def test_multiple_checks() -> None:
    """Test multiple checks on the same column."""

    class Schema(pa.DataFrameModel):
        a: Series[int]

        @pa.check("a")
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

        @pa.check("a")
        @classmethod
        def int_column_gt_0(cls, series: pd.Series) -> Iterable[bool]:
            return series > 0

    schema = Schema.to_schema()
    assert len(schema.columns["a"].checks) == 2

    df = pd.DataFrame({"a": [0]})
    err_msg = r"int_column_gt_0"
    with pytest.raises(pa.errors.SchemaErrors, match=err_msg):
        schema.validate(df, lazy=True)

    df = pd.DataFrame({"a": [101]})
    err_msg = r"int_column_lt_100"
    with pytest.raises(pa.errors.SchemaErrors, match=err_msg):
        schema.validate(df, lazy=True)


def test_check_multiple_columns() -> None:
    """Test a single check decorator targeting multiple columns."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[int]

        @pa.check("a", "b")
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

    df = pd.DataFrame({"a": [101], "b": [200]})
    with pytest.raises(pa.errors.SchemaErrors) as e:
        Schema.validate(df, lazy=True)

    assert len(e.value.message["DATA"]) == 1


def test_check_regex() -> None:
    """Test the regex argument of the check decorator."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        abc: Series[int]
        cba: Series[int]

        @pa.check("^a", regex=True)
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

    df = pd.DataFrame({"a": [101], "abc": [1], "cba": [200]})
    with pytest.raises(pa.errors.SchemaErrors) as e:
        Schema.validate(df, lazy=True)

    assert len(e.value.message["DATA"]) == 1


def test_inherit_dataframemodel_fields() -> None:
    """Test that columns and indices are inherited."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        idx: Index[str]

    class Mid(Base):
        b: Series[str]
        idx: Index[str]

    class Child(Mid):
        b: Series[int]  # type: ignore

    expected = pa.DataFrameSchema(
        name="Child",
        columns={"a": pa.Column(int), "b": pa.Column(int)},
        index=pa.Index(str),
    )

    assert expected == Child.to_schema()


def test_inherit_dataframemodel_fields_multiple() -> None:
    """Test that fields are inherited via multiple inheritance of mixins.

    Each base class must inherit from ``DataFrameModel`` for its fields to be
    collected (see the "Multiple Inheritance" docs section). Mixing in a plain
    class whose fields are not collected raises a ``KeyError``.
    """

    class A(pa.DataFrameModel):
        a: Series[int]

    class B(pa.DataFrameModel):
        b: Series[int]

    class C(A, B):
        c: Series[int]

    expected = pa.DataFrameSchema(
        name="C",
        columns={
            "a": pa.Column(int),
            "b": pa.Column(int),
            "c": pa.Column(int),
        },
    )
    assert expected == C.to_schema()

    class PlainMixin:  # does not inherit from DataFrameModel
        d: Series[int]

    class D(pa.DataFrameModel, PlainMixin):
        e: Series[int]

    with pytest.raises(KeyError):
        D.to_schema()


def test_inherit_dataframemodel_fields_alias() -> None:
    """Test that columns and index aliases are inherited."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        idx: Index[str]

    class Mid(Base):
        b: Series[str] = pa.Field(alias="_b")
        idx: Index[str]

    class ChildOverrideAttr(Mid):
        b: Series[int]  # type: ignore

    class ChildOverrideAlias(Mid):
        b: Series[str] = pa.Field(alias="new_b")

    class ChildNewAttr(Mid):
        c: Series[int]

    class ChildEmpty(Mid):
        pass

    expected_mid = pa.DataFrameSchema(
        name="Mid",
        columns={"a": pa.Column(int), "_b": pa.Column(str)},
        index=pa.Index(str),
    )
    expected_child_override_attr = expected_mid.rename_columns(
        {"_b": "b"}
    ).update_column("b", dtype=int)
    expected_child_override_attr.name = "ChildOverrideAttr"

    expected_child_override_alias = expected_mid.rename_columns(
        {"_b": "new_b"}
    )
    expected_child_override_alias.name = "ChildOverrideAlias"

    expected_child_new_attr = expected_mid.add_columns(
        {
            "c": pa.Column(int),
        }
    )
    expected_child_new_attr.name = "ChildNewAttr"

    expected_child_empty = deepcopy(expected_mid)
    expected_child_empty.name = "ChildEmpty"

    assert expected_mid == Mid.to_schema()
    assert expected_child_override_attr == ChildOverrideAttr.to_schema()
    assert expected_child_override_alias == ChildOverrideAlias.to_schema()
    assert expected_child_new_attr == ChildNewAttr.to_schema()
    assert expected_child_empty == ChildEmpty.to_schema()


def test_inherit_field_checks() -> None:
    """Test that checks are inherited and overridden."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        abc: Series[int]

        @pa.check("^a", regex=True)
        @classmethod
        def a_max(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

        @pa.check("a")
        @classmethod
        def a_min(cls, series: pd.Series) -> Iterable[bool]:
            return series > 1

    class Child(Base):
        @pa.check("a")
        @classmethod
        def a_max(cls, series: pd.Series) -> Iterable[bool]:
            return series < 10

    schema = Child.to_schema()
    assert len(schema.columns["a"].checks) == 2
    assert len(schema.columns["abc"].checks) == 0

    df = pd.DataFrame({"a": [15], "abc": [100]})
    err_msg = r"a_max"
    with pytest.raises(pa.errors.SchemaErrors, match=err_msg):
        schema.validate(df, lazy=True)


def test_dataframe_check() -> None:
    """Test dataframe checks."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[int]

        @pa.dataframe_check
        @classmethod
        def value_max(cls, df: pd.DataFrame) -> Iterable[bool]:
            return df < 200  # type: ignore

    class Child(Base):
        @pa.dataframe_check()
        @classmethod
        def value_min(cls, df: pd.DataFrame) -> Iterable[bool]:
            return df > 0  # type: ignore

        @pa.dataframe_check
        @classmethod
        def value_max(cls, df: pd.DataFrame) -> Iterable[bool]:
            return df < 100  # type: ignore

    schema = Child.to_schema()
    assert len(schema.checks) == 2

    df = pd.DataFrame({"a": [101, 1], "b": [1, 0]})
    with pytest.raises(pa.errors.SchemaErrors) as e:
        schema.validate(df, lazy=True)

    assert len(e.value.message["DATA"]) == 1


def test_dataframe_check_passthrough_kwargs() -> None:
    """Test dataframe checks with passthrough kwargs."""

    class MockTypesOne(Enum):
        ONE = 1
        TWO = 2
        THREE = 3

    class MockTypesTwo(Enum):
        AVG = "avg"
        SUM = "sum"
        MEAN = "mean"

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[str]

        @pa.dataframe_check(column="a", enum=MockTypesOne)
        @classmethod
        def type_id_valid(
            cls, df: pd.DataFrame, column: str, enum: type[Enum]
        ) -> Iterable[bool]:
            return cls._field_in_enum(df, column, enum)  # type: ignore

        @pa.dataframe_check(column="b", enum=MockTypesTwo)
        @classmethod
        def calc_type_valid(
            cls, df: pd.DataFrame, column: str, enum: type[Enum]
        ) -> Iterable[bool]:
            return cls._field_in_enum(df, column, enum)  # type: ignore

        @classmethod
        def _field_in_enum(
            cls, df: pd.DataFrame, column: str, enum: type[Enum]
        ) -> Iterable[bool]:
            return df[column].isin([member.value for member in enum])  # type: ignore

    schema = Base.to_schema()
    assert len(schema.checks) == 2

    df = pd.DataFrame({"a": [1, 2], "b": ["avg", "mean"]})
    schema.validate(df, lazy=True)


def test_registered_dataframe_checks(
    extra_registered_checks: None,  # pylint: disable=unused-argument
) -> None:
    """Check that custom check inheritance works"""
    # pylint: disable=unused-variable

    @pax.register_check_method(statistics=["one_arg"])
    def base_check(df, *, one_arg):
        # pylint: disable=unused-argument
        return True

    @pax.register_check_method(statistics=["one_arg", "two_arg"])
    def child_check(df, *, one_arg, two_arg):
        # pylint: disable=unused-argument
        return True

    # pylint: enable=unused-variable

    check_vals = {
        "one_arg": 150,
        "two_arg": "hello",
        "one_arg_prime": "not_150",
    }

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[int]

        class Config:
            no_param_check = ()
            no_param_check_ellipsis = ...
            base_check = check_vals["one_arg"]

    class Child(Base):
        class Config:
            base_check = check_vals["one_arg_prime"]
            child_check = {
                "one_arg": check_vals["one_arg"],
                "two_arg": check_vals["two_arg"],
            }

    base = Base.to_schema()
    child = Child.to_schema()

    expected_stats_base = {
        "no_param_check": {},
        "no_param_check_ellipsis": {},
        "base_check": {"one_arg": check_vals["one_arg"]},
    }

    expected_stats_child = {
        "no_param_check": {},
        "no_param_check_ellipsis": {},
        "base_check": {"one_arg": check_vals["one_arg_prime"]},
        "child_check": {
            "one_arg": check_vals["one_arg"],
            "two_arg": check_vals["two_arg"],
        },
    }

    assert {b.name: b.statistics for b in base.checks} == expected_stats_base
    assert {c.name: c.statistics for c in child.checks} == expected_stats_child

    # check that unregistered checks raise
    with pytest.raises(AttributeError, match=".*custom checks.*"):

        class ErrorSchema(pa.DataFrameModel):
            class Config:
                unknown_check = {}  # type: ignore[var-annotated]

        # Check lookup happens at validation/to_schema conversion time
        # This means that you can register checks after defining a Config,
        # but also because of caching you can refer to a check that no longer
        # exists for some order of operations.
        ErrorSchema.to_schema()


def test_config() -> None:
    """Test that Config can be inherited and translate into DataFrameSchema options."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        idx_1: Index[str]
        idx_2: Index[str]

        class Config:
            name = "Base schema"
            coerce = True
            ordered = True
            multiindex_coerce = True
            multiindex_strict = True
            multiindex_name: str | None = "mi"
            unique_column_names = True
            add_missing_columns = True

    class Child(Base):
        b: Series[int]

        class Config:
            name = "Child schema"
            strict = True
            multiindex_strict = False
            description = "foo"
            title = "bar"

    expected = pa.DataFrameSchema(
        columns={"a": pa.Column(int), "b": pa.Column(int)},
        index=pa.MultiIndex(
            [pa.Index(str, name="idx_1"), pa.Index(str, name="idx_2")],
            coerce=True,
            strict=False,
            name="mi",
        ),
        name="Child schema",
        coerce=True,
        strict=True,
        ordered=True,
        unique_column_names=True,
        add_missing_columns=True,
        description="foo",
        title="bar",
    )

    assert expected == Child.to_schema()


def test_multiindex_unique() -> None:
    class Base(pa.DataFrameModel):
        a: Series[int]
        idx_1: Index[str]
        idx_2: Index[str]

        class Config:
            name = "Base schema"
            coerce = True
            ordered = True
            multiindex_coerce = True
            multiindex_strict = True
            multiindex_unique = ["idx_1", "idx_2"]
            multiindex_name: str | None = "mi"
            unique_column_names = True
            add_missing_columns = True

    expected = pa.DataFrameSchema(
        columns={"a": pa.Column(int)},
        index=pa.MultiIndex(
            [pa.Index(str, name="idx_1"), pa.Index(str, name="idx_2")],
            coerce=True,
            strict=True,
            name="mi",
            unique=["idx_1", "idx_2"],
        ),
        name="Base schema",
        coerce=True,
        ordered=True,
        unique_column_names=True,
        add_missing_columns=True,
    )

    assert expected == Base.to_schema()


def test_add_missing_columns_nullable_date_with_nat_default() -> None:
    """Ensure nullable Date fields with NaT defaults validate when auto-added."""

    class Schema(pa.DataFrameModel):
        index: Series[int] = pa.Field(ge=0)
        confirmation_date: pa.Date = pa.Field(
            nullable=True,
            coerce=True,
            default=pd.NaT,
        )

        class Config:
            add_missing_columns = True
            coerce = True
            strict = "filter"

    validated = Schema.validate(pd.DataFrame({"index": [1, 1]}))

    assert validated["confirmation_date"].isna().all()
    assert validated["confirmation_date"].dtype == object


def test_multiindex_strict_valid_schema() -> None:
    """Test that multiindex_strict=True passes validation with correct levels."""

    class StrictMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_strict = True

    correct_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2)], names=["level_a", "level_b"]
    )
    correct_df = pd.DataFrame({"value": [1.0, 2.0]}, index=correct_index)

    result = StrictMultiIndexSchema.validate(correct_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_strict_fails_with_extra_levels() -> None:
    """Test that multiindex_strict=True fails when the multiindex has extra levels."""

    class StrictMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_strict = True

    extra_level_index = pd.MultiIndex.from_tuples(
        [("A", 1, "extra"), ("B", 2, "extra2")],
        names=["level_a", "level_b", "level_c"],  # level_c is extra
    )
    extra_level_df = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=extra_level_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="MultiIndex has extra levels at positions \\[2\\]",
    ):
        StrictMultiIndexSchema.validate(extra_level_df)


def test_multiindex_strict_fails_with_multiple_extra_levels() -> None:
    """Test that multiindex_strict=True correctly identifies multiple extra levels."""

    class StrictMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_strict = True

    # DataFrame with multiple extra levels should fail
    multiple_extra_index = pd.MultiIndex.from_tuples(
        [("A", 1, "extra1", "extra2"), ("B", 2, "extra3", "extra4")],
        names=[
            "level_a",
            "level_b",
            "level_c",
            "level_d",
        ],  # level_c and level_d are extra
    )
    multiple_extra_df = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=multiple_extra_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="MultiIndex has extra levels at positions \\[2, 3\\]",
    ):
        StrictMultiIndexSchema.validate(multiple_extra_df)


def test_multiindex_strict_false_allows_extra_levels() -> None:
    """Test that multiindex_strict=False allows extra levels."""

    class NonStrictMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_strict = False

    extra_level_index = pd.MultiIndex.from_tuples(
        [("A", 1, "extra"), ("B", 2, "extra2")],
        names=[
            "level_a",
            "level_b",
            "level_c",
        ],  # level_c is extra but should be allowed
    )
    extra_level_df = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=extra_level_index
    )

    result = NonStrictMultiIndexSchema.validate(extra_level_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_unique_validation_passes() -> None:
    """Test that multiindex_unique validation passes with unique index combinations."""

    class UniqueMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = ["level_a", "level_b"]

    unique_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("C", 3)],  # All unique combinations
        names=["level_a", "level_b"],
    )
    unique_df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=unique_index)

    result = UniqueMultiIndexSchema.validate(unique_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_unique_subset_levels_passes() -> None:
    """Test that multiindex_unique passes when specified levels are unique."""

    class SubsetUniqueSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        level_c: Index[str]
        value: Series[float]

        class Config:
            multiindex_unique = [
                "level_a",
                "level_b",
            ]  # Only check these two levels

    # level_a+level_b combinations are unique, even though level_c might repeat
    unique_subset_index = pd.MultiIndex.from_tuples(
        [
            ("A", 1, "X"),
            ("B", 2, "X"),
            ("C", 3, "X"),
        ],  # level_c repeats but level_a+level_b is unique
        names=["level_a", "level_b", "level_c"],
    )
    unique_subset_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=unique_subset_index
    )

    result = SubsetUniqueSchema.validate(unique_subset_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_unique_validation_fails_with_duplicates() -> None:
    """Test that multiindex_unique validation fails with duplicate index combinations."""

    class UniqueMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = ["level_a", "level_b"]

    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 1)],  # ("A", 1) appears twice
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a', 'level_b'\\)' not unique:",
    ):
        UniqueMultiIndexSchema.validate(duplicate_df)


def test_multiindex_unique_single_level_string() -> None:
    """Test that multiindex_unique works with a single level name as string."""

    class SingleLevelUniqueSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = "level_a"  # Single level as string

    # level_a has duplicates
    duplicate_single_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 3)],  # "A" appears twice in level_a
        names=["level_a", "level_b"],
    )
    duplicate_single_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_single_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a',\\)' not unique:",
    ):
        SingleLevelUniqueSchema.validate(duplicate_single_df)


def test_multiindex_unique_numeric_positions() -> None:
    """Test that multiindex_unique works with numeric level positions."""

    class NumericUniqueSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = [0, 1]  # Check positions 0 and 1

    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 1)],  # ("A",1) combination repeats
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a', 'level_b'\\)' not unique:",
    ):
        NumericUniqueSchema.validate(duplicate_df)


def test_multiindex_unique_true_checks_entire_index() -> None:
    """Test that multiindex_unique=True checks the entire index for uniqueness."""

    class FullUniqueSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = True  # Check entire index

    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 1)],  # Full index has duplicates
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="MultiIndex not unique:",
    ):
        FullUniqueSchema.validate(duplicate_df)


def test_multiindex_unique_mixed_names_and_positions() -> None:
    """Test that multiindex_unique handles mixed level names and positions."""

    class MixedRefsSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        level_c: Index[str]
        value: Series[float]

        class Config:
            multiindex_unique = ["level_a", 2]  # Mix name and position

    # level_a (pos 0) + level_c (pos 2) should be unique
    duplicate_mixed_index = pd.MultiIndex.from_tuples(
        [
            ("A", 1, "X"),
            ("B", 2, "Y"),
            ("A", 3, "X"),
        ],  # ("A", "X") appears twice
        names=["level_a", "level_b", "level_c"],
    )
    duplicate_mixed_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_mixed_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a', 'level_c'\\)' not unique:",
    ):
        MixedRefsSchema.validate(duplicate_mixed_df)


def test_multiindex_unique_subset_levels_fails() -> None:
    """Test that multiindex_unique fails when only specified levels have duplicates."""

    class SubsetUniqueSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        level_c: Index[str]
        value: Series[float]

        class Config:
            multiindex_unique = [
                "level_a",
                "level_b",
            ]  # Only check these two levels

    # Full index is unique, but level_a+level_b combinations are not
    duplicate_subset_index = pd.MultiIndex.from_tuples(
        [
            ("A", 1, "X"),
            ("B", 2, "Y"),
            ("A", 1, "Z"),
        ],  # ("A", 1) appears twice
        names=["level_a", "level_b", "level_c"],
    )
    duplicate_subset_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_subset_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a', 'level_b'\\)' not unique:",
    ):
        SubsetUniqueSchema.validate(duplicate_subset_df)


@pytest.mark.parametrize(
    "multiindex_unique_value,description",
    [
        (None, "None explicitly allows duplicates"),
        (False, "False explicitly allows duplicates"),
        ([], "Empty list allows duplicates"),
    ],
)
def test_multiindex_unique_allows_duplicates(
    multiindex_unique_value, description
) -> None:
    """Test that various multiindex_unique values allow duplicate index combinations."""

    class NonUniqueMultiIndexSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = multiindex_unique_value

    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 1)],  # ("A", 1) appears twice
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    result = NonUniqueMultiIndexSchema.validate(duplicate_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_unique_with_invalid_level_names() -> None:
    """Test that multiindex_unique silently ignores invalid level names (consistent with DataFrame behavior)."""

    class InvalidLevelSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = [
                "level_a",
                "nonexistent_level",
            ]  # One valid, one invalid

    # Should still check level_a for duplicates and fail
    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 3)],  # level_a has duplicates
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\('level_a',\\)' not unique:",
    ):
        InvalidLevelSchema.validate(duplicate_df)


def test_multiindex_unique_with_all_invalid_level_names() -> None:
    """Test that multiindex_unique allows duplicates when all specified levels are invalid."""

    class AllInvalidLevelSchema(pa.DataFrameModel):
        level_a: Index[str]
        level_b: Index[int]
        value: Series[float]

        class Config:
            multiindex_unique = [
                "nonexistent_level",
                "another_invalid",
            ]  # All invalid

    # Should pass validation since no valid levels are specified for uniqueness checking
    duplicate_index = pd.MultiIndex.from_tuples(
        [("A", 1), ("B", 2), ("A", 1)],  # Has duplicates but should be ignored
        names=["level_a", "level_b"],
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    result = AllInvalidLevelSchema.validate(duplicate_df)
    assert isinstance(result, pd.DataFrame)


def test_multiindex_unique_with_actual_unnamed_levels() -> None:
    """Test that multiindex_unique works when schema has unnamed levels (check_name=False)."""

    class UnnamedLevelSchema(pa.DataFrameModel):
        # Use check_name=False to avoid name checking for unnamed levels
        level_0: Index[str] = pa.Field(check_name=False)
        level_1: Index[int] = pa.Field(check_name=False)
        value: Series[float]

        class Config:
            multiindex_unique = [0, 1]  # Use numeric positions

    # Create index with None names (unnamed levels)
    duplicate_index = pd.MultiIndex.from_tuples(
        [
            ("A", 1),
            ("B", 2),
            ("A", 1),
        ],  # Duplicate combination at positions 0,1
        names=[None, None],  # Unnamed levels
    )
    duplicate_df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=duplicate_index
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match="levels '\\(0, 1\\)' not unique:",
    ):
        UnnamedLevelSchema.validate(duplicate_df)


def test_config_docstrings() -> None:
    class Model(pa.DataFrameModel):
        """foo"""

        a: Series[int]

    assert Model.__doc__ == Model.to_schema().description


class Input(pa.DataFrameModel):
    a: Series[int]
    b: Series[int]
    idx: Index[str]


class Output(Input):
    c: Series[int]


def test_check_types() -> None:
    @pa.check_types
    def transform(df: DataFrame[Input]) -> DataFrame[Output]:
        return df.assign(c=lambda x: x.a + x.b)  # type: ignore

    data = pd.DataFrame(
        {"a": [1, 2, 3], "b": [4, 5, 6]}, index=pd.Index(["a", "b", "c"])
    )
    assert isinstance(transform(data), pd.DataFrame)  # type: ignore

    for invalid_data in [
        data.drop(columns="a"),
        data.drop(columns="b"),
        data.assign(a=["a", "b", "c"]),
        data.assign(b=["a", "b", "c"]),
        data.reset_index(drop=True),
    ]:
        with pytest.raises(pa.errors.SchemaError):
            transform(invalid_data)  # type: ignore


def test_alias() -> None:
    """Test that columns and indices can be aliased."""

    class Schema(pa.DataFrameModel):
        col_2020: Series[int] = pa.Field(alias=2020)
        idx: Index[int] = pa.Field(alias="_idx", check_name=True)

        @pa.check(2020)
        @classmethod
        def int_column_lt_100(cls, series: pd.Series) -> Iterable[bool]:
            return series < 100

    schema = Schema.to_schema()
    assert len(schema.columns) == 1
    assert schema.columns.get(2020, None) is not None
    assert schema.index.name == "_idx"

    df = pd.DataFrame({2020: [99]}, index=[0])
    df.index.name = "_idx"
    assert len(Schema.to_schema().columns[2020].checks) == 1
    assert isinstance(Schema.validate(df), pd.DataFrame)

    # test multiindex
    class MISchema(pa.DataFrameModel):
        idx1: Index[int] = pa.Field(alias="index0")
        idx2: Index[int] = pa.Field(alias="index1")

    actual = [index.name for index in MISchema.to_schema().index.indexes]
    assert actual == ["index0", "index1"]


def test_inherit_alias() -> None:
    """Test that aliases are inherited and can be overwritten."""

    # Three cases to consider per annotation:
    #   - Field omitted
    #   - Field
    #   - Field with alias

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[int] = pa.Field()
        c: Series[int] = pa.Field(alias="_c")

    class ChildExtend(Base):
        extra: Series[str]

    schema_ext = ChildExtend.to_schema()
    assert len(schema_ext.columns) == 4
    assert schema_ext.columns.get("a") == pa.Column(int, name="a")
    assert schema_ext.columns.get("b") == pa.Column(int, name="b")
    assert schema_ext.columns.get("_c") == pa.Column(int, name="_c")
    assert schema_ext.columns.get("extra") == pa.Column(str, name="extra")

    class ChildOmitted(Base):
        a: Series[str]  # type: ignore
        b: Series[str]  # type: ignore
        c: Series[str]  # type: ignore

    schema_omitted = ChildOmitted.to_schema()
    assert len(schema_omitted.columns) == 3
    assert schema_omitted.columns.get("a") == pa.Column(str, name="a")
    assert schema_omitted.columns.get("b") == pa.Column(str, name="b")
    assert schema_omitted.columns.get("c") == pa.Column(str, name="c")

    class ChildField(Base):
        a: Series[str] = pa.Field()  # type: ignore
        b: Series[str] = pa.Field()  # type: ignore
        c: Series[str] = pa.Field()  # type: ignore

    schema_field = ChildField.to_schema()
    assert len(schema_field.columns) == 3
    assert schema_field.columns.get("a") == pa.Column(str, name="a")
    assert schema_field.columns.get("b") == pa.Column(str, name="b")
    assert schema_field.columns.get("c") == pa.Column(str, name="c")

    class ChildAlias(Base):
        a: Series[str] = pa.Field(alias="_a")  # type: ignore
        b: Series[str] = pa.Field(alias="_b")  # type: ignore
        c: Series[str] = pa.Field(alias="_c")  # type: ignore

    schema_alias = ChildAlias.to_schema()
    assert len(schema_alias.columns) == 3
    assert schema_alias.columns.get("_a") == pa.Column(str, name="_a")
    assert schema_alias.columns.get("_b") == pa.Column(str, name="_b")
    assert schema_alias.columns.get("_c") == pa.Column(str, name="_c")


def test_inherit_alias_after_metaclass_access():
    """Test that aliases are inherited after metaclass annotations access.
    This guards against a bug caused by annotations leaking from parent classes
    to child classes as noted in PEP 749, see
    https://peps.python.org/pep-0749/#pre-existing-bugs"""
    _ = MetaModel.__annotations__

    class Base(pa.DataFrameModel):
        a: Series[int] = pa.Field(alias="_a")

    class Child(Base):
        pass

    assert list(Child.to_schema().columns.keys()) == ["_a"]


def test_field_name_access():
    """Test that column and index names can be accessed through the class"""

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[int] = pa.Field()
        c: Series[int] = pa.Field(alias="_c")
        d: Series[int] = pa.Field(alias=123)
        i1: Index[int]
        i2: Index[int] = pa.Field()

    assert Base.a == "a"
    assert Base.b == "b"
    assert Base.c == "_c"
    assert Base.d == 123
    assert Base.i1 == "i1"
    assert Base.i2 == "i2"


def test_field_name_access_inherit() -> None:
    """Test that column and index names can be accessed through the class"""

    class Base(pa.DataFrameModel):
        a: Series[int]
        b: Series[int] = pa.Field()
        c: Series[int] = pa.Field(alias="_c")
        d: Series[int] = pa.Field(alias=123)
        i1: Index[int]
        i2: Index[int] = pa.Field()

    class Child(Base):
        b: Series[str] = pa.Field(alias="_b")  # type: ignore
        c: Series[str]  # type: ignore
        d: Series[str] = pa.Field()  # type: ignore
        extra1: Series[int]
        extra2: Series[int] = pa.Field()
        extra3: Series[int] = pa.Field(alias="_extra3")
        i1: Index[str]  # type: ignore
        i3: Index[int] = pa.Field(alias="_i3")

    expected_base = pa.DataFrameSchema(
        name="Base",
        columns={
            "a": pa.Column(int),
            "b": pa.Column(int),
            "_c": pa.Column(int),
            123: pa.Column(int),
        },
        index=pa.MultiIndex(
            [
                pa.Index(int, name="i1"),
                pa.Index(int, name="i2"),
            ]
        ),
    )

    expected_child = pa.DataFrameSchema(
        name="Child",
        columns={
            "a": pa.Column(int),
            "_b": pa.Column(str),
            "c": pa.Column(str),
            "d": pa.Column(str),
            "extra1": pa.Column(int),
            "extra2": pa.Column(int),
            "_extra3": pa.Column(int),
        },
        index=pa.MultiIndex(
            [
                pa.Index(str, name="i1"),
                pa.Index(int, name="i2"),
                pa.Index(int, name="_i3"),
            ]
        ),
    )

    assert expected_base == Base.to_schema()
    assert expected_child == Child.to_schema()
    assert Child.a == "a"
    assert Child.b == "_b"
    assert Child.c == "c"
    assert Child.d == "d"
    assert Child.extra1 == "extra1"
    assert Child.extra2 == "extra2"
    assert Child.extra3 == "_extra3"
    assert Child.i1 == "i1"
    assert Child.i2 == "i2"
    assert Child.i3 == "_i3"


def test_column_access_regex() -> None:
    """Test that column regex alias is reflected in schema attribute."""

    class Schema(pa.DataFrameModel):
        col_regex: Series[str] = pa.Field(alias="column_([0-9])+", regex=True)

    assert Schema.col_regex == "column_([0-9])+"


def test_schema_name_override():
    """
    Test that setting name in Config manually does not propagate to other
    DataFrameModels.
    """

    class Foo(pa.DataFrameModel):
        pass

    class Bar(pa.DataFrameModel):
        pass

    assert Foo.Config.name == "Foo"

    Foo.Config.name = "foo"

    assert Foo.Config.name == "foo"
    assert Bar.Config.name == "Bar"


def test_validate_coerce_on_init():
    """Test that DataFrame[Schema] validates and coerces on initialization."""

    class Schema(pa.DataFrameModel):
        state: Series[str]
        city: Series[str]
        price: Series[float] = pa.Field(
            in_range={"min_value": 5, "max_value": 20}
        )

        class Config:
            coerce = True

    class SchemaNoCoerce(Schema):
        class Config:
            coerce = False

    raw_data = {
        "state": ["NY", "FL", "GA", "CA"],
        "city": ["New York", "Miami", "Atlanta", "San Francisco"],
        "price": [8, 12, 10, 16],
    }
    pandera_validated_df = DataFrame[Schema](raw_data)
    pandas_df = pd.DataFrame(raw_data)
    assert_frame_equal(pandera_validated_df, Schema.validate(pandas_df))
    assert isinstance(pandera_validated_df, DataFrame)
    assert isinstance(pandas_df, pd.DataFrame)

    with pytest.raises(
        pa.errors.SchemaError,
        match="^expected series 'price' to have type float64, got int64$",
    ):
        DataFrame[SchemaNoCoerce](raw_data)


def test_validate_on_init_module():
    """Make sure validation on initialization works when run as a module."""
    path = os.path.join(
        os.path.dirname(__file__),
        "modules",
        "validate_on_init.py",
    )
    result = runpy.run_path(path)
    expected = pd.DataFrame([], columns=["a"], dtype=np.int64)
    pd.testing.assert_frame_equal(result["validated_dataframe"], expected)


def test_from_records_validates_the_schema():
    """Test that DataFrame.from_records validates against the model."""

    class Schema(pa.DataFrameModel):
        state: Series[str]
        city: Series[str]
        price: Series[float]
        postal_code: Series[int] | None = pa.Field(nullable=True)

    raw_data = [
        {
            "state": "NY",
            "city": "New York",
            "price": 8.0,
        },
        {
            "state": "FL",
            "city": "Miami",
            "price": 12.0,
        },
    ]
    pandera_validated_df = DataFrame.from_records(Schema, raw_data)
    pandas_df = pd.DataFrame.from_records(raw_data)
    assert pandera_validated_df.equals(Schema.validate(pandas_df))
    assert isinstance(pandera_validated_df, DataFrame)
    assert isinstance(pandas_df, pd.DataFrame)

    raw_data = [
        {
            "state": "NY",
            "city": "New York",
        },
        {
            "state": "FL",
            "city": "Miami",
        },
    ]

    with pytest.raises(
        pa.errors.SchemaError,
        match="^column 'price' not in dataframe",
    ):
        DataFrame.from_records(Schema, raw_data)


def test_from_records_raises_on_check_failure():
    """Field checks run when building a dataframe via from_records."""

    class Schema(pa.DataFrameModel):
        state: Series[str]
        city: Series[str]
        price: Series[int] = pa.Field(
            in_range={"min_value": 5, "max_value": 20}
        )

    raw_data = {
        "state": ["NY", "FL", "GA", "CA"],
        "city": ["New York", "Miami", "Atlanta", "San Francisco"],
        "price": [8, 12, 10, 40],
    }
    with pytest.raises(
        pa.errors.SchemaError,
        match=r"Column 'price' failed element-wise validator",
    ):
        DataFrame.from_records(Schema, raw_data)


def test_from_records_invokes_parser_when_coerce_true() -> None:
    """Ensure from_records uses DataFrameModel validation hooks."""

    class Schema(pa.DataFrameModel):
        c: Series[float] = pa.Field(alias="B", coerce=True)

        @pa.parser("B")
        def my_parser(cls, series: pd.Series) -> Series[float]:
            return series.astype(float) + 1

    raw_data = [
        {"B": "1"},
        {"B": "2"},
    ]

    expected = pd.DataFrame({"B": [2.0, 3.0]})
    assert_frame_equal(DataFrame.from_records(Schema, raw_data), expected)


def test_from_records_sets_the_index_from_schema():
    """Test that DataFrame.from_records applies index kwargs from the schema."""

    class Schema(pa.DataFrameModel):
        state: Index[str] = pa.Field(check_name=True)
        city: Series[str]
        price: Series[float]

    raw_data = [
        {
            "state": "NY",
            "city": "New York",
            "price": 8.0,
        },
        {
            "state": "FL",
            "city": "Miami",
            "price": 12.0,
        },
    ]
    pandera_validated_df = DataFrame.from_records(Schema, raw_data)
    pandas_df = pd.DataFrame.from_records(raw_data, index=["state"])
    assert pandera_validated_df.equals(Schema.validate(pandas_df))
    assert isinstance(pandera_validated_df, DataFrame)
    assert isinstance(pandas_df, pd.DataFrame)


def test_from_records_sorts_the_columns():
    """Test that from_records orders columns to match the schema."""

    class Schema(pa.DataFrameModel):
        state: Series[str]
        city: Series[str]
        price: Series[float]

    raw_data = [
        {
            "city": "New York",
            "price": 8.0,
            "state": "NY",
        },
        {
            "price": 12.0,
            "state": "FL",
            "city": "Miami",
        },
    ]
    pandera_validated_df = DataFrame.from_records(Schema, raw_data)
    pandas_df = pd.DataFrame.from_records(raw_data)[["state", "city", "price"]]
    assert pandera_validated_df.equals(Schema.validate(pandas_df))
    assert isinstance(pandera_validated_df, DataFrame)
    assert isinstance(pandas_df, pd.DataFrame)


def test_schema_model_generic_inheritance() -> None:
    """Test that a dataframe model subclass can also inherit from typing.Generic"""

    T = TypeVar("T")

    class Foo(pa.DataFrameModel, Generic[T]):
        @classmethod
        def bar(cls) -> T:
            raise NotImplementedError

    class Bar1(Foo[int]):
        @classmethod
        def bar(cls) -> int:
            return 1

    class Bar2(Foo[str]):
        @classmethod
        def bar(cls) -> str:
            return "1"

    with pytest.raises(NotImplementedError):
        Foo.bar()
    assert Bar1.bar() == 1
    assert Bar2.bar() == "1"


def test_generic_no_generic_fields() -> None:
    T = TypeVar("T", int, float, str)

    class GenericModel(pa.DataFrameModel, Generic[T]):
        x: Series[int]

    GenericModel.to_schema()


def test_generic_model_single_generic_field() -> None:
    T = TypeVar("T", int, float, str)

    class GenericModel(pa.DataFrameModel, Generic[T]):
        x: Series[int]
        y: Series[T]

    with pytest.raises(SchemaInitError):
        GenericModel.to_schema()

    class IntModel(GenericModel[int]): ...

    IntModel.to_schema()

    class FloatModel(GenericModel[float]): ...

    FloatModel.to_schema()

    IntModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}))
    with pytest.raises(SchemaError):
        FloatModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}))

    with pytest.raises(SchemaError):
        IntModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5, 6]}))
    FloatModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5, 6]}))


def test_generic_optional_field() -> None:
    T = TypeVar("T", int, float, str)

    class GenericModel(pa.DataFrameModel, Generic[T]):
        x: Series[int]
        y: Series[T] | None

    class IntYModel(GenericModel[int]): ...

    IntYModel.validate(pd.DataFrame({"x": [1, 2, 3]}))
    IntYModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}))
    with pytest.raises(SchemaError):
        IntYModel.validate(
            pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
        )

    class FloatYModel(GenericModel[float]): ...

    FloatYModel.validate(pd.DataFrame({"x": [1, 2, 3]}))
    with pytest.raises(SchemaError):
        FloatYModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}))
    FloatYModel.validate(pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]}))


def test_generic_nullable_field() -> None:
    """Preserve nullable values through generic substitution."""
    T = TypeVar("T", int, float, str)

    class GenericModel(pa.DataFrameModel, Generic[T]):
        value: T = pa.Field(nullable=True)

    class IntModel(GenericModel[int]): ...

    column = IntModel.to_schema().columns["value"]
    assert column.dtype == pa.Column(int).dtype
    assert column.nullable


def test_generic_model_multiple_inheritance() -> None:
    T = TypeVar("T", int, float, str)

    class GenericYModel(pa.DataFrameModel, Generic[T]):
        x: Series[int]
        y: Series[T]

    class GenericZModel(pa.DataFrameModel, Generic[T]):
        z: Series[T]

    class IntYFloatZModel(GenericYModel[int], GenericZModel[float]): ...

    IntYFloatZModel.to_schema()
    IntYFloatZModel.validate(
        pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "z": [1.0, 2.0, 3.0]})
    )
    with pytest.raises(SchemaError):
        IntYFloatZModel.validate(
            pd.DataFrame(
                {"x": [1, 2, 3], "y": [4.0, 5.0, 6.0], "z": [1, 2, 3]}
            )
        )
    with pytest.raises(SchemaError):
        IntYFloatZModel.validate(
            pd.DataFrame(
                {"x": ["a", "b", "c"], "y": [4, 5, 6], "z": [1.0, 2.0, 3.0]}
            )
        )

    class FloatYIntZModel(GenericYModel[float], GenericZModel[int]): ...

    FloatYIntZModel.to_schema()
    with pytest.raises(SchemaError):
        FloatYIntZModel.validate(
            pd.DataFrame(
                {"x": [1, 2, 3], "y": [4, 5, 6], "z": [1.0, 2.0, 3.0]}
            )
        )
    FloatYIntZModel.validate(
        pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0], "z": [1, 2, 3]})
    )
    with pytest.raises(SchemaError):
        FloatYIntZModel.validate(
            pd.DataFrame(
                {"x": ["a", "b", "c"], "y": [4.0, 5.0, 6.0], "z": [1, 2, 3]}
            )
        )


def test_multiple_generic() -> None:
    """Test that a generic schema with multiple types is handled correctly"""
    T1 = TypeVar("T1", int, float, str)
    T2 = TypeVar("T2", int, float, str)

    class GenericModel(pa.DataFrameModel, Generic[T1, T2]):
        y: Series[T1]
        z: Series[T2]

    class IntYFloatZModel(GenericModel[int, float]): ...

    IntYFloatZModel.to_schema()
    IntYFloatZModel.to_schema()
    IntYFloatZModel.validate(
        pd.DataFrame({"y": [4, 5, 6], "z": [1.0, 2.0, 3.0]})
    )
    with pytest.raises(SchemaError):
        IntYFloatZModel.validate(
            pd.DataFrame({"y": [4.0, 5.0, 6.0], "z": [1, 2, 3]})
        )

    class FloatYIntZModel(GenericModel[float, int]): ...

    FloatYIntZModel.to_schema()
    with pytest.raises(SchemaError):
        FloatYIntZModel.validate(
            pd.DataFrame({"y": [4, 5, 6], "z": [1.0, 2.0, 3.0]})
        )
    FloatYIntZModel.validate(
        pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0], "z": [1, 2, 3]})
    )


def test_repeated_generic() -> None:
    """Test that repeated use of Generic in a class hierarchy results in the correct types"""
    T1 = TypeVar("T1", int, float, str)
    T2 = TypeVar("T2", int, float, str)
    T3 = TypeVar("T3", int, float, str)

    class GenericYZModel(pa.DataFrameModel, Generic[T1, T2]):
        y: Series[T1]
        z: Series[T2]

    class IntYGenericZModel(GenericYZModel[int, T3], Generic[T3]): ...

    with pytest.raises(SchemaInitError):
        IntYGenericZModel.to_schema()

    class IntYFloatZModel(IntYGenericZModel[float]): ...

    IntYFloatZModel.validate(
        pd.DataFrame({"y": [4, 5, 6], "z": [1.0, 2.0, 3.0]})
    )
    with pytest.raises(SchemaError):
        IntYFloatZModel.validate(
            pd.DataFrame({"y": [4.0, 5.0, 6.0], "z": [1, 2, 3]})
        )


def test_pandas_fields_metadata():
    """
    Test schema and metadata on field
    """

    class PanderaSchema(pa.DataFrameModel):
        id: Series[int] = pa.Field(
            gt=5,
            metadata={
                "usecase": ["telco", "retail"],
                "category": "product_pricing",
            },
        )
        product_name: Series[str] = pa.Field(str_startswith="B")
        price: Series[float] = pa.Field()

        class Config:
            name = "product_info"
            strict = True
            coerce = True
            metadata = {"category": "product-details"}

    expected = {
        "product_info": {
            "columns": {
                "id": {
                    "usecase": ["telco", "retail"],
                    "category": "product_pricing",
                },
                "product_name": None,
                "price": None,
            },
            "dataframe": {"category": "product-details"},
        }
    }
    assert PanderaSchema.get_metadata() == expected


def test_field_type_metadata_propagation():
    """``FieldType[T, pa.Field(...)]`` should propagate field metadata
    (description, title, unique, checks, etc.) to
    the resulting schema. See https://github.com/unionai-oss/pandera/issues/2110.
    """

    class Schema(pa.DataFrameModel):
        name: FieldType[str, pa.Field(description="Name of the person")]
        age: int = pa.Field(ge=0, description="Age of the person")
        month: FieldType[
            int,
            pa.Field(ge=1, le=12, description="Month of the year"),
        ]
        identifier: FieldType[int, pa.Field(unique=True, title="Identifier")]
        tag: FieldType[str, pa.Field(metadata={"k": "v"})]

    schema = Schema.to_schema()

    assert schema.columns["name"].description == "Name of the person"
    assert schema.columns["age"].description == "Age of the person"
    assert schema.columns["month"].description == "Month of the year"
    assert schema.columns["identifier"].unique is True
    assert schema.columns["identifier"].title == "Identifier"
    assert schema.columns["tag"].metadata == {"k": "v"}

    # ``ge``/``le`` checks defined inside the FieldType metadata should
    # also be applied during validation.
    valid = pd.DataFrame(
        {
            "name": ["Alice"],
            "age": [25],
            "month": [3],
            "identifier": [1],
            "tag": ["x"],
        }
    )
    Schema.validate(valid)

    invalid = valid.copy()
    invalid["month"] = [13]
    with pytest.raises(SchemaError):
        Schema.validate(invalid)


def test_field_type_metadata_no_dedup():
    """Independent ``FieldType`` metadata objects must remain distinct."""

    class ModelA(pa.DataFrameModel):
        value: FieldType[int, pa.Field(ge=18, le=100)]

    class ModelB(pa.DataFrameModel):
        value: FieldType[int, pa.Field(unique=True, title="ID")]

    schema_a = ModelA.to_schema()
    schema_b = ModelB.to_schema()

    assert len(schema_a.columns["value"].checks) == 2
    assert schema_b.columns["value"].unique is True
    assert schema_b.columns["value"].title == "ID"
    # ModelB should not have inherited ModelA's range checks.
    assert schema_b.columns["value"].checks == []


def test_field_type_explicit_assignment_wins():
    """An explicit ``pa.Field(...)`` assignment takes precedence."""

    class Schema(pa.DataFrameModel):
        value: FieldType[int, pa.Field(description="from metadata")] = (
            pa.Field(description="from assignment")
        )

    schema = Schema.to_schema()
    assert schema.columns["value"].description == "from assignment"


def test_index_field_metadata_persistence() -> None:
    test_metadata = {"test_key": "test_value"}

    class MyModel(pa.DataFrameModel):
        index_field: Index[float] = pa.Field(
            title="Index Field", metadata=test_metadata
        )

    class_schema = MyModel.to_schema()

    assert class_schema.index.metadata == test_metadata


def test_parse_single_column():
    """Test that a single column can be parsed from a DataFrame"""

    class Schema(pa.DataFrameModel):
        col1: pa.typing.Series[float]
        col2: pa.typing.Series[float]

        # parsers at the column level
        @pa.parser("col1")
        def sqrt(cls, series):
            return series.transform("sqrt")

    assert Schema.validate(
        pd.DataFrame({"col1": [1.0, 4.0, 9.0], "col2": [1.0, 4.0, 9.0]})
    ).equals(
        pd.DataFrame({"col1": [1, 2, 3], "col2": [1, 4, 9]}).astype(float)
    )


def test_parse_dataframe():
    """Test that a single column can be parsed from a DataFrame"""

    class Schema(pa.DataFrameModel):
        col1: pa.typing.Series[float]
        col2: pa.typing.Series[float]

        # parsers at the dataframe level
        @pa.dataframe_parser
        def dataframe_sqrt(cls, df):
            return df.transform("sqrt")

    assert Schema.validate(
        pd.DataFrame({"col1": [1.0, 4.0, 9.0], "col2": [1.0, 4.0, 9.0]})
    ).equals(
        pd.DataFrame({"col1": [1, 2, 3], "col2": [1, 2, 3]}).astype(float)
    )


def test_parse_both_dataframe_and_column():
    """Test that a single column can be parsed from a DataFrame"""

    class Schema(pa.DataFrameModel):
        col1: pa.typing.Series[float]
        col2: pa.typing.Series[float]

        # parsers at the column level
        @pa.parser("col1")
        def sqrt(cls, series):
            return series.transform("sqrt")

        # parsers at the dataframe level
        @pa.dataframe_parser
        def dataframe_sqrt(cls, df):
            return df.transform("sqrt")

    assert Schema.validate(
        pd.DataFrame({"col1": [1.0, 16.0, 81.0], "col2": [1.0, 4.0, 9.0]})
    ).equals(
        pd.DataFrame({"col1": [1, 2, 3], "col2": [1, 2, 3]}).astype(float)
    )


def test_parse_non_existing() -> None:
    """Test a parser on a non-existing column."""

    class Schema(pa.DataFrameModel):
        col1: pa.typing.Series[float]
        col2: pa.typing.Series[float]

        # parsers at the column level
        @pa.parser("nope")
        def sqrt(cls, series):
            return series.transform("sqrt")

    err_msg = "Parser sqrt is assigned to a non-existing field 'nope'"
    with pytest.raises(pa.errors.SchemaInitError, match=err_msg):
        Schema.to_schema()


def test_parse_regex() -> None:
    """Test the regex argument of the parse decorator."""

    class Schema(pa.DataFrameModel):
        a: Series[float]
        abc: Series[float]
        cba: Series[float]

        @pa.parser("^a", regex=True)
        @classmethod
        def sqrt(cls, series):
            return series.transform("sqrt")

    df = pd.DataFrame({"a": [121.0], "abc": [1.0], "cba": [200.0]})

    assert Schema.validate(df).equals(  # type: ignore [attr-defined]
        pd.DataFrame({"a": [11.0], "abc": [1.0], "cba": [200.0]})
    )


def test_inherit_and_override_field_parsers() -> None:
    """Test that field parsers are inherited and overridden in subclasses."""

    class Base(pa.DataFrameModel):
        a: Series[int]
        abc: Series[int]

        @pa.parser("^a", regex=True)
        @classmethod
        def transform(cls, series: pd.Series) -> pd.Series:
            return series + 100

        @pa.parser("a")
        @classmethod
        def add_one(cls, series: pd.Series) -> pd.Series:
            return series + 1

    class Child(Base):
        @pa.parser("a")
        @classmethod
        def transform(cls, series: pd.Series) -> pd.Series:
            return series * 2

    schema = Child.to_schema()
    assert len(schema.columns["a"].parsers) == 2
    assert len(schema.columns["abc"].parsers) == 0

    df = pd.DataFrame({"a": [1, 2], "abc": [10, 20]})
    result = Child.validate(df)
    assert result["a"].tolist() == [3, 5]
    assert result["abc"].tolist() == [10, 20]

    base_result = Base.validate(df)
    assert base_result["a"].tolist() == [102, 103]
    assert base_result["abc"].tolist() == [110, 120]


def test_override_dataframe_parser() -> None:
    """Test that dataframe parsers can be overridden in subclasses."""
    parent_calls = 0

    class Base(pa.DataFrameModel):
        a: Series[int]

        @pa.dataframe_parser
        @classmethod
        def transform_df(cls, df: pd.DataFrame) -> pd.DataFrame:
            nonlocal parent_calls
            parent_calls += 1
            return df.assign(a=df["a"] + 100)

    class Child(Base):
        @pa.dataframe_parser
        @classmethod
        def transform_df(cls, df: pd.DataFrame) -> pd.DataFrame:
            return df.assign(a=df["a"] * 2)

    schema = Child.to_schema()
    assert len(schema.parsers) == 1

    df = pd.DataFrame({"a": [1, 2]})
    result = Child.validate(df)
    assert result["a"].tolist() == [2, 4]
    assert parent_calls == 0

    base_result = Base.validate(df)
    assert base_result["a"].tolist() == [101, 102]
    assert parent_calls == 1


def test_override_derivation_parser() -> None:
    """Test that derivation parsers can be overridden in subclasses."""
    parent_calls = 0

    class Base(pa.DataFrameModel):
        x: Series[int]
        y: Series[int]

        @pa.parser("y", source="x")
        @classmethod
        def derive_y(cls, series: pd.Series) -> pd.Series:
            nonlocal parent_calls
            parent_calls += 1
            return series + 100

    class Child(Base):
        @pa.parser("y", source="x")
        @classmethod
        def derive_y(cls, series: pd.Series) -> pd.Series:
            return series * 2

    schema = Child.to_schema()
    assert len(schema.parsers) == 1

    df = pd.DataFrame({"x": [1, 2]})
    result = Child.validate(df)
    assert result["y"].tolist() == [2, 4]
    assert parent_calls == 0

    base_result = Base.validate(df)
    assert base_result["y"].tolist() == [101, 102]
    assert parent_calls == 1


def test_override_parser_multilevel_inheritance() -> None:
    """Test parser override across multi-level inheritance."""

    class GrandParent(pa.DataFrameModel):
        a: Series[int]
        b: Series[int]

        @pa.parser("a")
        @classmethod
        def parse_a(cls, series: pd.Series) -> pd.Series:
            return series + 100

    class Parent(GrandParent):
        @pa.parser("b")
        @classmethod
        def parse_b(cls, series: pd.Series) -> pd.Series:
            return series + 10

    class Child(Parent):
        @pa.parser("a")
        @classmethod
        def parse_a(cls, series: pd.Series) -> pd.Series:
            return series * 2

    schema = Child.to_schema()
    assert len(schema.columns["a"].parsers) == 1
    assert len(schema.columns["b"].parsers) == 1

    df = pd.DataFrame({"a": [1, 2], "b": [1, 2]})
    child_result = Child.validate(df)
    assert child_result["a"].tolist() == [2, 4]
    assert child_result["b"].tolist() == [11, 12]

    parent_result = Parent.validate(df)
    assert parent_result["a"].tolist() == [101, 102]
    assert parent_result["b"].tolist() == [11, 12]


def test_pandera_dtype() -> None:
    class Schema(pa.DataFrameModel):
        a: Series[pa.Float]
        b: Series[pa.Int]
        c: Series[pa.String]

    df = pd.DataFrame({"a": [1.0], "b": [1], "c": ["1"]})
    assert Schema.validate(df).equals(  # type: ignore [attr-defined]
        pd.DataFrame({"a": [1.0], "b": [1], "c": ["1"]})
    )


def test_empty() -> None:
    """Test to generate an empty DataFrameModel."""

    class Schema(pa.DataFrameModel):
        a: Series[pa.Float]
        b: Series[pa.Int]
        c: Series[pa.String]
        d: Series[pa.DateTime]
        e: Series[list]
        f: Series[tuple]
        g: Series[dict]

    df = Schema.empty()
    assert df.empty
    assert Schema.validate(df).empty  # type: ignore [attr-defined]


def test_empty_with_dtype_unconstrained_column() -> None:
    """Test to generate an empty DataFrameModel with unconstrained columns.

    Regression test for #2637: ``Series[Any]`` and bare ``Series``
    annotations produce columns whose ``dtype`` is ``None``.
    """

    class AnySeriesSchema(pa.DataFrameModel):
        value: Series[Any]
        count: Series[int]

    class BareSeriesSchema(pa.DataFrameModel):
        value: Series
        count: Series[int]

    for model in (AnySeriesSchema, BareSeriesSchema):
        schema = model.to_schema()
        assert schema.columns["value"].dtype is None

        df = model.empty()
        assert df.empty
        assert list(df.columns) == ["value", "count"]
        assert pd.api.types.is_integer_dtype(df["count"])
        assert model.validate(df).empty  # type: ignore [attr-defined]


def test_empty_with_multi_index() -> None:
    """Test to generate an empty DataFrameModel with a named multi index"""

    class Schema(pa.DataFrameModel):
        idx1: Index[str]
        idx2: Index[int]
        value: Series[float]

    df = Schema.empty()
    assert df.empty
    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.names == ["idx1", "idx2"]
    dtype_level_0 = df.index.get_level_values(0)
    dtype_level_1 = df.index.get_level_values(1)
    # pandas 3.0 uses StringDtype for strings, earlier uses object
    assert pd.api.types.is_object_dtype(
        dtype_level_0
    ) or pd.api.types.is_string_dtype(dtype_level_0)
    assert pd.api.types.is_integer_dtype(dtype_level_1)


def test_empty_with_index() -> None:
    class Schema(pa.DataFrameModel):
        idx: Index[int] = pa.Field(check_name=True)
        value: Series[float]

    df = Schema.empty()
    assert df.empty
    assert df.index.name == "idx"
    assert pd.api.types.is_integer_dtype(df.index.dtype)


def test_model_with_pydantic_base_model_with_df_init():
    """
    Test that a dataframe can be initialized within a pydantic base model that
    defines the dataframe model as a class attribute.
    """
    from pydantic import BaseModel

    # pylint: disable=unused-variable
    class PydanticModel(BaseModel):
        class PanderaDataFrameModel(pa.DataFrameModel):
            """The DF we use to represent code/label/description associations."""

            field: pa.typing.Series[Any]

        df: pa.typing.DataFrame[PanderaDataFrameModel] = pd.DataFrame(
            {"field": [1, 2, 3]}
        )


def test_field_on_missing_warns_for_optional_column():
    """Field(on_missing='warn') warns when the optional column is absent."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[str] | None = pa.Field(on_missing="warn")
        c: Series[str] | None  # no on_missing -> stays silent

    df = pd.DataFrame({"a": [1, 2]})
    with pytest.warns(SchemaWarning, match="optional column 'b'") as record:
        Schema.validate(df)
    messages = [str(w.message) for w in record]
    assert not any("'c'" in m for m in messages)


def test_config_on_missing_columns_warns_for_optional_column():
    """Config.on_missing_columns applies to every optional column."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[str] | None

        class Config:
            on_missing_columns = "warn"

    df = pd.DataFrame({"a": [1, 2]})
    with pytest.warns(SchemaWarning, match="optional column 'b'"):
        Schema.validate(df)


def test_on_missing_default_does_not_warn():
    """Without on_missing configured, missing optional columns are silent."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[str] | None

    df = pd.DataFrame({"a": [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Schema.validate(df)


def test_field_on_missing_invalid_value_raises_init_error():
    """An invalid on_missing value raises a SchemaInitError."""

    class Schema(pa.DataFrameModel):
        a: Series[int]
        b: Series[str] | None = pa.Field(on_missing="raise")

    with pytest.raises(SchemaInitError, match="on_missing must be"):
        Schema.validate(pd.DataFrame({"a": [1, 2]}))
