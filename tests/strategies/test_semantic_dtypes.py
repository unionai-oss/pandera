"""Tests for semantic string dtypes (``pandera.dtypes.Name``, ``ZipCode``...).

Covers dtype resolution in each engine, validation (a semantic dtype
validates like ``str``), DataFrameModel annotations, realistic synthesis and
the deprecated ``semantic=`` keyword they replace.
"""

import warnings

import pandas as pd
import pytest

import pandera.pandas as pa
from pandera import dtypes
from pandera.api.synthesis.semantic import (
    SemanticType,
    resolve_semantic,
    semantic_from_dtype,
)
from pandera.engines import pandas_engine
from pandera.typing import Index, Series

pytest.importorskip("hypothesis")

SEMANTIC_DTYPES = dtypes.SEMANTIC_STRING_DTYPES


def _has_faker() -> bool:
    try:
        import faker  # noqa: F401
    except ImportError:
        return False
    return True


requires_faker = pytest.mark.skipif(
    not _has_faker(), reason="faker not installed"
)


@pytest.mark.parametrize("semantic_dtype", SEMANTIC_DTYPES)
def test_semantic_dtype_is_string(semantic_dtype):
    """Every semantic dtype is a string dtype with a known category."""
    assert dtypes.is_string(semantic_dtype)
    assert dtypes.is_string(semantic_dtype())
    assert semantic_from_dtype(semantic_dtype()) is SemanticType(
        semantic_dtype.semantic
    )
    assert str(semantic_dtype()) == semantic_dtype.semantic


def test_pandas_exports_semantic_dtypes():
    for semantic_dtype in SEMANTIC_DTYPES:
        assert getattr(pa, semantic_dtype.__name__) is semantic_dtype


@pytest.mark.parametrize("semantic_dtype", SEMANTIC_DTYPES)
@pytest.mark.parametrize("instance", [True, False])
def test_pandas_engine_resolves_semantic_dtype(semantic_dtype, instance):
    """The pandas engine keeps the category and builds on its string dtype."""
    engine_dtype = pandas_engine.Engine.dtype(
        semantic_dtype() if instance else semantic_dtype
    )
    string_dtype = pandas_engine.Engine.dtype(str)
    assert isinstance(engine_dtype, semantic_dtype)
    assert isinstance(engine_dtype, type(string_dtype))
    assert engine_dtype.type == string_dtype.type
    assert engine_dtype.check(string_dtype)


def test_polars_engine_resolves_semantic_dtype():
    pl = pytest.importorskip("polars")
    from pandera.engines import polars_engine

    for semantic_dtype in SEMANTIC_DTYPES:
        engine_dtype = polars_engine.Engine.dtype(semantic_dtype)
        assert isinstance(engine_dtype, semantic_dtype)
        assert isinstance(engine_dtype, polars_engine.String)
        assert engine_dtype.type == pl.Utf8


def test_ibis_engine_resolves_semantic_dtype():
    pytest.importorskip("ibis")
    from pandera.engines import ibis_engine

    engine_dtype = ibis_engine.Engine.dtype(dtypes.ZipCode)
    assert isinstance(engine_dtype, dtypes.ZipCode)
    assert isinstance(engine_dtype, ibis_engine.String)


def test_pandas_validation_matches_str():
    """A semantic dtype validates and coerces exactly like ``str``."""
    schema = pa.DataFrameSchema(
        {
            "name": pa.Column(pa.Name),
            "zip_code": pa.Column(pa.ZipCode, coerce=True),
        }
    )
    valid = pd.DataFrame({"name": ["Ada", "Grace"], "zip_code": [94105, 2]})
    validated = schema.validate(valid)
    assert validated["zip_code"].tolist() == ["94105", "2"]

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"name": [1, 2], "zip_code": ["1", "2"]}))


def test_pandas_model_annotation_keeps_semantic_dtype():
    class Customer(pa.DataFrameModel):
        name: Series[pa.Name]
        email: Series[pa.Email]
        zip_code: Index[pa.ZipCode]

    schema = Customer.to_schema()
    assert isinstance(schema.columns["name"].dtype, pa.Name)
    assert isinstance(schema.columns["email"].dtype, pa.Email)
    assert isinstance(schema.index.dtype, pa.ZipCode)
    Customer.validate(
        pd.DataFrame(
            {"name": ["Ada"], "email": ["ada@example.com"]},
            index=pd.Index(["94105"], name="zip_code"),
        )
    )


def test_polars_model_annotation_keeps_semantic_dtype():
    pl = pytest.importorskip("polars")
    import pandera.polars as pl_pa

    class Customer(pl_pa.DataFrameModel):
        name: dtypes.Name
        zip_code: dtypes.ZipCode

    schema = Customer.to_schema()
    assert isinstance(schema.columns["name"].dtype, dtypes.Name)
    assert isinstance(schema.columns["zip_code"].dtype, dtypes.ZipCode)
    Customer.validate(pl.DataFrame({"name": ["Ada"], "zip_code": ["94105"]}))
    with pytest.raises(pl_pa.errors.SchemaError):
        Customer.validate(pl.DataFrame({"name": [1], "zip_code": ["94105"]}))


def test_resolve_semantic_prefers_explicit_value():
    assert resolve_semantic(None, pa.Name()) is SemanticType.NAME
    assert resolve_semantic("email", pa.Name()) is SemanticType.EMAIL
    assert resolve_semantic(None, dtypes.String()) is None


@requires_faker
def test_pandas_semantic_dtype_synthesis():
    schema = pa.DataFrameSchema(
        {
            "name": pa.Column(pa.Name),
            "email": pa.Column(pa.Email),
            "country": pa.Column(
                pa.Country, pa.Check.isin(["Canada", "France", "Japan"])
            ),
        }
    )
    a = schema.example(size=5, synthesis_backend="faker", seed=3)
    b = schema.example(size=5, synthesis_backend="faker", seed=3)
    pd.testing.assert_frame_equal(a, b)
    schema.validate(a)
    assert all("@" in email for email in a["email"])
    assert all(" " in name for name in a["name"])


@requires_faker
def test_semantic_dtype_matches_deprecated_semantic_output():
    """Switching from ``semantic=`` to a dtype keeps the generated data."""
    with pytest.warns(FutureWarning):
        old = pa.DataFrameSchema({"x": pa.Column(str, semantic="postal_code")})
    new = pa.DataFrameSchema({"x": pa.Column(pa.ZipCode)})
    pd.testing.assert_frame_equal(
        old.example(size=4, synthesis_backend="faker", seed=11),
        new.example(size=4, synthesis_backend="faker", seed=11),
    )


@requires_faker
def test_polars_semantic_dtype_synthesis():
    pytest.importorskip("polars")
    import pandera.polars as pl_pa

    class Customer(pl_pa.DataFrameModel):
        company: dtypes.Company
        job: dtypes.Job

    df = Customer.example(size=3, synthesis_backend="faker", seed=5)
    Customer.validate(df)
    assert df.equals(
        Customer.example(size=3, synthesis_backend="faker", seed=5)
    )


class TestDeprecatedSemanticKeyword:
    """``semantic=`` still works, but warns and points to the dtype."""

    def test_column_warns_with_replacement(self):
        with pytest.warns(FutureWarning, match=r"pandera\.dtypes\.ZipCode"):
            column = pa.Column(str, semantic="postal_code")
        assert column.semantic is SemanticType.POSTAL_CODE

    def test_warning_points_at_caller(self):
        with pytest.warns(FutureWarning) as record:
            pa.Index(str, semantic="city")
        assert record[0].filename == __file__

    def test_semantic_without_dtype_replacement(self):
        with pytest.warns(FutureWarning, match="no semantic data type"):
            pa.Column("datetime64[ns]", semantic="datetime")

    def test_field_warns_once(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")

            class Model(pa.DataFrameModel):
                name: Series[str] = pa.Field(semantic="name")

            schema = Model.to_schema()
        messages = [w for w in record if issubclass(w.category, FutureWarning)]
        assert len(messages) == 1
        assert "pandera.dtypes.Name" in str(messages[0].message)
        assert schema.columns["name"].semantic is SemanticType.NAME

    def test_update_column_keeps_semantic_without_warning(self):
        with pytest.warns(FutureWarning):
            schema = pa.DataFrameSchema(
                {"x": pa.Column(str, semantic="email")}
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            updated = schema.update_column("x", nullable=True)
            updated_many = schema.update_columns({"x": {"nullable": True}})
        assert updated.columns["x"].semantic is SemanticType.EMAIL
        assert updated_many.columns["x"].semantic is SemanticType.EMAIL

    def test_no_warning_without_semantic(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pa.Column(pa.Name)
            pa.Field()
