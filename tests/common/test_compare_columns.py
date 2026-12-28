"""Cross-backend tests for checks that compare two columns."""

import pytest

from pandera.api.checks import COLUMN_COMPARISONS, CompareColumns
from pandera.errors import SchemaErrors

# left: [1, 2, 3, null], right: [2, 2, 2, 2]
PASSING_ROWS = {
    "equal_to": [False, True, False],
    "not_equal_to": [True, False, True],
    "greater_than": [False, False, True],
    "greater_than_or_equal_to": [False, True, True],
    "less_than": [True, False, False],
    "less_than_or_equal_to": [True, True, False],
}


def _validates(backend, schema, data) -> bool:
    try:
        schema.validate(backend.make_frame(data), lazy=True)
    except SchemaErrors as exc:
        assert [e.check.name for e in exc.schema_errors] == ["compare_columns"]
        return False
    return True


@pytest.mark.parametrize("operator", COLUMN_COMPARISONS)
@pytest.mark.parametrize("row", range(3))
def test_compare_columns(backend, operator, row):
    """Each operator gives the expected result for each pair of values."""
    schema = backend.DataFrameSchema(
        checks=getattr(CompareColumns("left"), operator)("right")
    )
    data = {"left": [row + 1], "right": [2]}
    assert _validates(backend, schema, data) is PASSING_ROWS[operator][row]


@pytest.mark.parametrize("operator", COLUMN_COMPARISONS)
@pytest.mark.parametrize("ignore_na", [True, False])
@pytest.mark.parametrize(
    "null_row", [(None, 2), (2, None), (None, None)], ids=str
)
def test_compare_columns_nulls(backend, operator, ignore_na, null_row):
    """Rows with a null pass or fail depending on ignore_na."""
    left = (
        2 if PASSING_ROWS[operator][1] else [1, 3][PASSING_ROWS[operator][2]]
    )
    data = {"left": [left, null_row[0]], "right": [2, null_row[1]]}
    schema = backend.DataFrameSchema(
        checks=getattr(CompareColumns("left"), operator)(
            "right", ignore_na=ignore_na
        )
    )
    assert _validates(backend, schema, data) is ignore_na
