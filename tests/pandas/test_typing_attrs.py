"""Metadata preservation when constructing typed pandas dataframes."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import pandera.pandas as pa
from pandera.typing import DataFrame, Series


class MetadataSchema(pa.DataFrameModel):
    value: Series[int] = pa.Field(ge=1, coerce=True)


@pytest.mark.parametrize("construction", ["positional", "keyword", "pipe"])
@pytest.mark.parametrize("values", [[1, 2], ["1", "2"]])
def test_typed_dataframe_preserves_independent_attrs(construction, values):
    """Validation keeps provenance without sharing mutable metadata."""
    source = pd.DataFrame({"value": values})
    source.attrs = {"origin": "synthetic", "units": {"value": ["count"]}}
    original = source.copy(deep=True)

    if construction == "keyword":
        result = DataFrame[MetadataSchema](data=source)
    elif construction == "pipe":
        result = source.pipe(DataFrame[MetadataSchema])
    else:
        result = DataFrame[MetadataSchema](source)

    assert result.attrs == source.attrs
    assert_frame_equal(result, pd.DataFrame({"value": [1, 2]}))
    assert_frame_equal(source, original)

    result.attrs["units"]["value"].append("changed")
    assert source.attrs["units"]["value"] == ["count"]


def test_typed_dataframe_still_rejects_invalid_values():
    """Metadata does not cause the schema to be considered prevalidated."""
    source = pd.DataFrame({"value": [0]})
    source.attrs = {"origin": "synthetic"}
    with pytest.raises(pa.errors.SchemaError):
        DataFrame[MetadataSchema](source)


def test_typed_dataframe_without_dataframe_input():
    """Ordinary constructor arguments continue to work without attrs."""
    result = DataFrame[MetadataSchema]([[1], [2]], columns=["value"])
    assert result.attrs == {}
    assert_frame_equal(result, pd.DataFrame({"value": [1, 2]}))


def test_dataframe_parser_can_update_copied_attrs():
    """Parsers see the metadata and can update it without changing input."""

    class ParsedSchema(MetadataSchema):
        @pa.dataframe_parser
        def annotate(cls, frame):
            frame.attrs["steps"].append("validated")
            return frame

    source = pd.DataFrame({"value": [1]})
    source.attrs = {"steps": ["loaded"]}
    result = DataFrame[ParsedSchema](source)

    assert result.attrs == {"steps": ["loaded", "validated"]}
    assert source.attrs == {"steps": ["loaded"]}
