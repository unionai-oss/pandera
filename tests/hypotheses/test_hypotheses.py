"""Tests the way Columns are checked against a Hypothesis."""

import pandas as pd
import pytest

from pandera import (
    Column,
    DataFrameSchema,
    Float,
    Hypothesis,
    Int,
    String,
    errors,
)

try:
    from scipy import stats  # pylint: disable=unused-import
except ImportError:  # pragma: no cover
    SCIPY_INSTALLED = False
else:
    SCIPY_INSTALLED = True


# skip all tests in module if "hypotheses" depends aren't installed
pytestmark = pytest.mark.skipif(
    not SCIPY_INSTALLED, reason='needs "hypotheses" module dependencies'
)


def test_dataframe_hypothesis_checks():
    """
    Test that two specific implementations of a Hypothesis work as expected
    and that using a Column that wasn't defined will error.
    """
    df = pd.DataFrame(
        {
            "col1": range(100, 201),
            "col2": range(0, 101),
        }
    )

    hypothesis_check_schema = DataFrameSchema(
        columns={
            "col1": Column(Int),
            "col2": Column(Int),
        },
        checks=[
            # two-sample test
            Hypothesis(
                test=stats.ttest_ind,
                samples=["col1", "col2"],
                relationship=lambda stat, pvalue, alpha=0.01: (
                    stat > 0 and pvalue / 2 < alpha
                ),
                relationship_kwargs={"alpha": 0.5},
            ),
            # one-sample test
            Hypothesis(
                test=stats.ttest_1samp,
                samples=["col1"],
                relationship=lambda stat, pvalue, alpha=0.01: (
                    stat > 0 and pvalue / 2 < alpha
                ),
                test_kwargs={"popmean": 50},
                relationship_kwargs={"alpha": 0.01},
            ),
        ],
    )

    hypothesis_check_schema.validate(df)

    # raise error when using groupby for a column that doesn't exist
    hypothesis_check_schema_groupby = DataFrameSchema(
        columns={
            "col1": Column(Int),
            "col2": Column(Int),
        },
        checks=[
            # two-sample test
            Hypothesis(
                test=stats.ttest_ind,
                samples=["col1", "col2"],
                groupby="col3",
                relationship=lambda stat, pvalue, alpha=0.01: (
                    stat > 0 and pvalue / 2 < alpha
                ),
                relationship_kwargs={"alpha": 0.5},
            ),
        ],
    )
    with pytest.raises(errors.SchemaDefinitionError):
        hypothesis_check_schema_groupby.validate(df)


def test_hypothesis():
    """Tests the different API calls of Hypothesis."""
    # Example df for tests:
    df = pd.DataFrame(
        {
            "height_in_feet": [6.5, 7, 6.1, 5.1, 4],
            "sex": ["M", "M", "F", "F", "F"],
        }
    )

    # Initialise the different ways of calling a test:
    schema_pass_ttest_on_alpha_val_1 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.two_sample_ttest(
                        sample1="M",
                        sample2="F",
                        groupby="sex",
                        relationship="greater_than",
                        alpha=0.5,
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    schema_pass_ttest_on_alpha_val_2 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis(
                        test=stats.ttest_ind,
                        samples=["M", "F"],
                        groupby="sex",
                        relationship="greater_than",
                        relationship_kwargs={"alpha": 0.5},
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    schema_pass_ttest_on_alpha_val_3 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.two_sample_ttest(
                        sample1="M",
                        sample2="F",
                        groupby="sex",
                        relationship="greater_than",
                        alpha=0.5,
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    schema_pass_ttest_on_custom_relationship = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis(
                        test=stats.ttest_ind,
                        samples=["M", "F"],
                        groupby="sex",
                        relationship=lambda stat, pvalue, alpha=0.01: (
                            stat > 0 and pvalue / 2 < alpha
                        ),
                        relationship_kwargs={"alpha": 0.5},
                    )
                ],
            ),
            "sex": Column(String),
        }
    )

    # Check the 3 happy paths are successful:
    schema_pass_ttest_on_alpha_val_1.validate(df)
    schema_pass_ttest_on_alpha_val_2.validate(df)
    schema_pass_ttest_on_alpha_val_3.validate(df)
    schema_pass_ttest_on_custom_relationship.validate(df)

    schema_fail_ttest_on_alpha_val_1 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.two_sample_ttest(
                        sample1="M",
                        sample2="F",
                        groupby="sex",
                        relationship="greater_than",
                        alpha=0.05,
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    schema_fail_ttest_on_alpha_val_2 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis(
                        test=stats.ttest_ind,
                        samples=["M", "F"],
                        groupby="sex",
                        relationship="greater_than",
                        relationship_kwargs={"alpha": 0.05},
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    schema_fail_ttest_on_alpha_val_3 = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.two_sample_ttest(
                        sample1="M",
                        sample2="F",
                        groupby="sex",
                        relationship="greater_than",
                        alpha=0.05,
                    ),
                ],
            ),
            "sex": Column(String),
        }
    )

    with pytest.raises(errors.SchemaError):
        schema_fail_ttest_on_alpha_val_1.validate(df)
    with pytest.raises(errors.SchemaError):
        schema_fail_ttest_on_alpha_val_2.validate(df)
    with pytest.raises(errors.SchemaError):
        schema_fail_ttest_on_alpha_val_3.validate(df)


def test_two_sample_ttest_hypothesis_relationships():
    """Check allowable relationships in two-sample ttest."""
    for relationship in Hypothesis.RELATIONSHIPS:
        schema = DataFrameSchema(
            {
                "height_in_feet": Column(
                    Float,
                    [
                        Hypothesis.two_sample_ttest(
                            sample1="M",
                            sample2="F",
                            groupby="sex",
                            relationship=relationship,
                            alpha=0.5,
                        ),
                    ],
                ),
                "sex": Column(String),
            }
        )
        assert isinstance(schema, DataFrameSchema)

    for relationship in ["foo", "bar", 1, 2, 3, None]:
        with pytest.raises(errors.SchemaInitError):
            DataFrameSchema(
                {
                    "height_in_feet": Column(
                        Float,
                        [
                            Hypothesis.two_sample_ttest(
                                sample1="M",
                                sample2="F",
                                groupby="sex",
                                relationship=relationship,
                                alpha=0.5,
                            ),
                        ],
                    ),
                    "sex": Column(String),
                }
            )


def test_one_sample_hypothesis():
    """Check one sample ttest."""
    schema = DataFrameSchema(
        {
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.one_sample_ttest(
                        popmean=5, relationship="greater_than", alpha=0.1
                    ),
                ],
            ),
        }
    )

    subset_schema = DataFrameSchema(
        {
            "group": Column(String),
            "height_in_feet": Column(
                Float,
                [
                    Hypothesis.one_sample_ttest(
                        sample="A",
                        groupby="group",
                        popmean=5,
                        relationship="greater_than",
                        alpha=0.1,
                    ),
                ],
            ),
        }
    )

    df = pd.DataFrame(
        {
            "height_in_feet": [8.1, 7, 6.5, 6.7, 5.1],
            "group": ["A", "A", "B", "B", "A"],
        }
    )
    schema.validate(df)
    subset_schema.validate(df)


@pytest.mark.parametrize(
    "alpha", [-1, 0, 1, 2, float("nan"), float("inf")]
)
def test_hypothesis_alpha_outside_unit_interval_is_rejected(alpha):
    """Alpha is a probability; outside (0, 1) the p-value comparison
    is decided before any data is seen (alpha=-1 passes an "equal"
    test, alpha=2 or NaN fails it, whatever the samples look like).
    """
    with pytest.raises(errors.SchemaInitError, match="alpha"):
        Hypothesis.one_sample_ttest(popmean=0, alpha=alpha)
    with pytest.raises(errors.SchemaInitError, match="alpha"):
        Hypothesis.two_sample_ttest(
            sample1="A", sample2="B", groupby="group", alpha=alpha
        )
    with pytest.raises(errors.SchemaInitError, match="alpha"):
        Hypothesis(test=stats.ttest_1samp, samples=["col1"], alpha=alpha)


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.5, 0.99])
def test_hypothesis_alpha_inside_unit_interval_still_builds(alpha):
    """The guard must not catch any significance level in (0, 1)."""
    assert Hypothesis.one_sample_ttest(popmean=0, alpha=alpha) is not None
