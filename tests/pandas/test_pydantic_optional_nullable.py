"""
Regression tests for Optional PydanticModel fields treated as required
(GitHub issue #2406).

When using ``Config.dtype = PydanticModel(Model)`` in a DataFrameModel,
optional fields (e.g. ``rating: Optional[int] = None``) were treated as
non-nullable, causing validation to fail with "non-nullable series
contains null values" even though the field is optional in the pydantic
model.

The fix: ``_build_pydantic_column`` now inspects the pydantic field's
annotation and default to determine whether the column should be nullable.
"""

from typing import Annotated, Literal, Optional

import pandas as pd
import pytest
from pydantic import BaseModel, Field, PositiveInt

import pandera.pandas as pa
from pandera.engines import pydantic_version
from pandera.engines.pandas_engine import PydanticModel

PYDANTIC_V2 = pydantic_version().release >= (2, 0, 0)


class BookWithOptionalRating(BaseModel):
    title: str
    rating: PositiveInt | None = None


class BookWithRequiredRating(BaseModel):
    title: str
    rating: PositiveInt


class OptionalBookSchema(pa.DataFrameModel):
    class Config:
        dtype = PydanticModel(BookWithOptionalRating)


class RequiredBookSchema(pa.DataFrameModel):
    class Config:
        dtype = PydanticModel(BookWithRequiredRating)


class TestOptionalPydanticFieldNullable:
    """Optional pydantic fields should produce nullable columns."""

    def test_optional_field_is_nullable_in_schema(self):
        """The schema should mark optional pydantic fields as nullable."""
        schema = OptionalBookSchema.to_schema()
        rating_col = schema.columns.get("rating")
        assert rating_col is not None, "rating column should exist"
        assert rating_col.nullable is True, (
            "Optional pydantic field should be nullable"
        )

    def test_required_field_is_not_nullable_in_schema(self):
        """The schema should mark required pydantic fields as non-nullable."""
        schema = RequiredBookSchema.to_schema()
        rating_col = schema.columns.get("rating")
        assert rating_col is not None, "rating column should exist"
        assert rating_col.nullable is False, (
            "Required pydantic field should not be nullable"
        )

    def test_title_field_is_not_nullable(self):
        """A required str field should not be nullable."""
        schema = OptionalBookSchema.to_schema()
        title_col = schema.columns.get("title")
        assert title_col is not None
        assert title_col.nullable is False

    def test_missing_optional_column_accepted(self):
        """A missing optional column should not raise a validation error."""
        df = pd.DataFrame({"title": ["Dune", "Foundation"]})
        result = OptionalBookSchema.validate(df)
        assert len(result) == 2

    def test_optional_column_with_none_values(self):
        """None values in an optional column should be accepted."""
        df = pd.DataFrame(
            {"title": ["Dune", "Foundation"], "rating": [None, None]}
        )
        result = OptionalBookSchema.validate(df)
        assert len(result) == 2

    def test_pep604_union_without_none_default_is_nullable(self):
        """PEP 604 unions (``T | None``) without ``= None`` should be nullable."""

        class Record(BaseModel):
            title: str
            note: str | None
            subtitle: str | None = "untitled"

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record))
        assert schema.columns["title"].nullable is False
        assert schema.columns["note"].nullable is True
        assert schema.columns["subtitle"].nullable is True

        df = pd.DataFrame(
            {
                "title": ["Dune", "Foundation"],
                "note": ["classic", None],
                "subtitle": [None, "sci-fi"],
            },
            dtype=object,
        )
        result = schema.validate(df)
        assert len(result) == 2

    def test_annotated_union_annotations_are_nullable(self):
        """Annotated unions should preserve nullability."""

        class Record(BaseModel):
            tag: Annotated[str | None, "meta"]
            opt_tag: Annotated[Optional[str], "meta"]  # noqa: UP045
            strict_tag: Annotated[str, "meta"]

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record))
        assert schema.columns["tag"].nullable is True
        assert schema.columns["opt_tag"].nullable is True
        assert schema.columns["strict_tag"].nullable is False

        df = pd.DataFrame(
            {
                "tag": ["a", None],
                "opt_tag": [None, "b"],
                "strict_tag": ["x", "y"],
            },
            dtype=object,
        )
        result = schema.validate(df)
        assert len(result) == 2

    @pytest.mark.skipif(
        not PYDANTIC_V2,
        reason="Pydantic v1 rejects None values for Literal[..., None]",
    )
    def test_literal_none_annotation_is_nullable(self):
        """Literal[..., None] fields should be nullable."""

        class Record(BaseModel):
            status: Literal["ok", None]

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record))
        assert schema.columns["status"].nullable is True

        df = pd.DataFrame({"status": ["ok", None]}, dtype=object)
        result = schema.validate(df)
        assert len(result) == 2

    def test_aliased_nullable_fields_are_nullable(self):
        """Aliased fields should resolve nullability from their model field."""

        class Record(BaseModel):
            title: str = Field(alias="bookTitle")
            note: Optional[str] = Field(alias="bookNote")  # noqa: UP045
            summary: str | None = Field(alias="bookSummary")
            extra: Optional[str] = Field(  # noqa: UP045
                default=None, alias="bookExtra"
            )

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record), strict=True)
        assert schema.columns["bookTitle"].nullable is False
        assert schema.columns["bookNote"].nullable is True
        assert schema.columns["bookSummary"].nullable is True
        assert schema.columns["bookExtra"].nullable is True

        df = pd.DataFrame(
            {
                "bookTitle": ["Dune", "Foundation"],
                "bookNote": ["great", None],
                "bookSummary": [None, "series"],
                "bookExtra": [None, None],
            },
            dtype=object,
        )
        result = schema.validate(df)
        assert len(result) == 2

    @pytest.mark.skipif(
        not PYDANTIC_V2,
        reason="serialization_alias and ConfigDict require Pydantic v2",
    )
    def test_serialization_alias_and_alias_generator_nullable(self):
        """serialization_alias and alias_generator should preserve nullable."""
        from pydantic import ConfigDict

        class Record(BaseModel):
            model_config = ConfigDict(
                alias_generator=lambda s: f"col_{s}",
            )

            name: str
            note: str | None
            label: str | None = Field(serialization_alias="outLabel")

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record))
        assert schema.columns["col_name"].nullable is False
        assert schema.columns["col_note"].nullable is True
        assert schema.columns["outLabel"].nullable is True

        df = pd.DataFrame(
            {
                "col_name": ["a", "b"],
                "col_note": ["x", None],
                "col_label": [None, "y"],
            },
            dtype=object,
        )
        result = schema.validate(df)
        assert result.columns.tolist() == ["col_name", "col_note", "outLabel"]
        assert len(result) == 2

    def test_aliased_field_colliding_with_another_field_name(self):
        """Alias lookup must match the serialized name, not another attr name."""

        class Record(BaseModel):
            first: str = Field(alias="second")
            second: str | None = Field(alias="third")

        schema = pa.DataFrameSchema(dtype=PydanticModel(Record))
        assert schema.columns["second"].nullable is False
        assert schema.columns["third"].nullable is True
