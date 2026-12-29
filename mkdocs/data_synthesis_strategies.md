# Data Synthesis Strategies { #data-synthesis-strategies }

*new in 0.6.0*

`pandera` provides a utility for generating synthetic data purely from
pandera schema or schema component objects. Under the hood, the schema metadata
is collected to create a data-generating strategy using
[hypothesis](https://hypothesis.readthedocs.io/en/latest/), which is a
property-based testing library.

Synthesis is available on every dataframe backend, and each backend returns its
own native container:

| Backend    | `strategy()` / `example()` return  | Docs                          |
|------------|------------------------------------|-------------------------------|
| pandas     | `pandas.DataFrame`                 | [here](#basic-usage)      |
| geopandas  | `GeoDataFrame` (pandas-backed)     | [here](#synthesis-backends) |
| polars     | `polars.DataFrame`                 | [here](#synthesis-backends) |
| ibis       | `ibis.Table`                       | [here](#synthesis-backends) |
| datafusion | `datafusion.DataFrame`             | [here](#synthesis-backends) |
| pyspark    | `pyspark.sql.DataFrame`            | [here](#synthesis-backends) |
| xarray     | `xarray.DataArray` / `Dataset`     | [here](#synthesis-xarray)  |

!!! note

    The data synthesis feature requires a pandera installation with the
    `strategies` dependency set:

    `pip install 'pandera[strategies]'`

    The `hypotheses` dependency set is for pandera hypothesis checks and does
    not install the `hypothesis` library.

!!! note

    By default the generated data uses `hypothesis` to generate random data that
    satisfies the schema. This means that the generated data will not be exactly
    the same as the data in the original dataset, and in many cases will not
    qualitatively look like the original data, however it will be valid according
    to the schema.

    The purpose of the `pandera generate` command is to help you test your schema
    and data validation logic, not to generate data that is exactly the same as the
    original data.

    To generate data that *looks* like real data, opt into a
    [realistic synthesis backend](#synthesis-backends) such as the built-in
    Faker backend.

## Basic Usage { #basic-usage }

Once you've defined a schema, it's easy to generate examples:

```python
import pandera.pandas as pa

schema = pa.DataFrameSchema(
    {
        "column1": pa.Column(int, pa.Check.eq(10)),
        "column2": pa.Column(float, pa.Check.eq(0.25)),
        "column3": pa.Column(str, pa.Check.eq("foo")),
    }
)
schema.example(size=3)
```

Note that here we've constrained the specific values in each column using
[`Check`](./reference/generated/pandera.api.checks.Check.html) s  in order to make the data generation process
deterministic for documentation purposes.

Both [`example`](./reference/generated/pandera.api.pandas.container.DataFrameSchema.example.html) and
[`strategy`](./reference/generated/pandera.api.pandas.container.DataFrameSchema.strategy.html) take the same
keyword arguments:

| Argument | Default | Meaning |
| :------- | :------ | :------ |
| `size` | `5` | Number of rows to generate. |
| `n_regex_columns` | `1` | Number of regex columns to synthesise. |
| `synthesis_backend` | *configured default* | Name of a [realistic synthesis backend](#synthesis-backends); `None` uses the pure-`hypothesis` path. |
| `seed` | `None` | Deterministic seed. Setting it makes output reproducible; leaving it `None` gives fresh data on every call. |

`strategy()` returns a `hypothesis` strategy for use in property-based tests;
`example()` is the convenience wrapper that draws a single frame from it.

## Usage in Unit Tests

The `example` method is available for all schemas and schema components, and
is primarily meant to be used interactively. It *could* be used in a script to
generate test cases, but `hypothesis` recommends against doing this and
instead using the `strategy` method to create a `hypothesis` strategy
that can be used in `pytest` unit tests.

```python
import hypothesis

def processing_fn(df):
    return df.assign(column4=df.column1 * df.column2)

@hypothesis.given(schema.strategy(size=5))
def test_processing_fn(dataframe):
    result = processing_fn(dataframe)
    assert "column4" in result
```

The above example is trivial, but you get the idea! Schema objects can create
a `strategy` that can then be collected by a [pytest](https://docs.pytest.org/en/latest/)
runner. We could also run the tests explicitly ourselves, or run it as a
`unittest.TestCase`. For more information on testing with hypothesis, see the
[hypothesis quick start guide](https://hypothesis.readthedocs.io/en/latest/quickstart.html#running-tests).

A more practical example involves using
[schema transformations](./dataframe_schemas.html#dataframeschema-transformations). We can modify
the function above to make sure that `processing_fn` actually outputs the
correct result:

```python
out_schema = schema.add_columns({"column4": pa.Column(float)})

@pa.check_output(out_schema)
def processing_fn(df):
    return df.assign(column4=df.column1 * df.column2)

@hypothesis.given(schema.strategy(size=5))
def test_processing_fn(dataframe):
    processing_fn(dataframe)
```

Now the `test_processing_fn` simply becomes an execution test, raising a
[`SchemaError`](./reference/generated/pandera.errors.SchemaError.html) if `processing_fn` doesn't add
`column4` to the dataframe.

## Strategies and Examples from DataFrame Models

You can also use the [class-based API](./dataframe_models.html) to generate examples.
Here's the equivalent dataframe model for the above examples:

```python
from pandera.typing import Series, DataFrame

class InSchema(pa.DataFrameModel):
    column1: Series[int] = pa.Field(eq=10)
    column2: Series[float] = pa.Field(eq=0.25)
    column3: Series[str] = pa.Field(eq="foo")

class OutSchema(InSchema):
    column4: Series[float]

@pa.check_types
def processing_fn(df: DataFrame[InSchema]) -> DataFrame[OutSchema]:
    return df.assign(column4=df.column1 * df.column2)

@hypothesis.given(InSchema.strategy(size=5))
def test_processing_fn(dataframe):
    processing_fn(dataframe)
```

## Checks as Constraints

As you may have noticed in the first example, [`Check`](./reference/generated/pandera.api.checks.Check.html) s
further constrain the data synthesized from a strategy. Without checks, the
`example` method would simply generate any value of the specified type. You
can specify multiple checks on a column and `pandera` should be able to
generate valid data under those constraints.

```python
schema_multiple_checks = pa.DataFrameSchema({
    "column1": pa.Column(
        float, checks=[
            pa.Check.gt(0),
            pa.Check.lt(1e10),
            pa.Check.notin([-100, -10, 0]),
        ]
    )
})

for _ in range(5):
    # generate 10 rows of the dataframe
    sample_data = schema_multiple_checks.example(size=3)

    # validate the sampled data
    schema_multiple_checks(sample_data)
```

One caveat here is that it's up to you to define a set of checks that are
jointly satisfiable. If not, an `Unsatisfiable` exception will be raised:

```python
import hypothesis

schema_multiple_checks = pa.DataFrameSchema({
    "column1": pa.Column(
        float, checks=[
            # nonsensical constraints
            pa.Check.gt(0),
            pa.Check.lt(-10),
        ]
    )
})

try:
    schema_multiple_checks.example(size=3)
except Exception as e:
    print(e)
```

### Check Strategy Chaining { #check-strategy-chaining }

When all the checks on a column are *built-in* checks (`gt`, `lt`,
`isin`, `notin`, `eq`, `ne`, `in_range`, `str_*`, etc.), pandera now
aggregates them into a single set of constraints and asks `hypothesis`
to generate values that satisfy them in one shot. There is no
*base-strategy-vs-chained-strategy* distinction in this path, so:

- Ordering of built-in checks does not matter — `Check.gt(0) & Check.lt(100)`
  generates the same distribution as `Check.lt(100) & Check.gt(0)`.
- Bounds intersect (the tightest wins): `Check.gt(0) & Check.gt(5)` is
  equivalent to a single `min_value=5, exclude_min=True` lower bound.
- `isin` / `notin` / `eq` and the numeric bounds are intersected as
  sets, so an unsatisfiable combination raises a
  [`SchemaDefinitionError`](./reference/generated/pandera.errors.SchemaDefinitionError.html) at strategy-construction
  time rather than after `hypothesis` exhausts itself.

When you mix a custom `Check(strategy=...)` with built-ins, the custom
strategy still runs *after* the merged built-in base. If your custom
strategy advertises base-mode support (its `strategy` parameter has
``None`` as the default), pandera emits a `DeprecationWarning` pointing
you at the new [constraint adapter API](#custom-constraints) so you
can migrate it onto the same single-shot generation path.

### In-line Custom Checks

One of the strengths of `pandera` is its flexibility with regard to defining
custom checks on the fly:

```python
schema_inline_check = pa.DataFrameSchema({
    "col": pa.Column(str, pa.Check(lambda s: s.isin({"foo", "bar"})))
})
```

One of the disadvantages of this is that the fallback strategy is to simply
apply the check to the generated data, which can be highly inefficient. In this
case, `hypothesis` will generate strings and try to find examples of strings
that are in the set `{"foo", "bar"}`, which will be very slow and most likely
raise an `Unsatisfiable` exception. To get around this limitation, you can
register custom checks and define strategies that correspond to them.

## Defining Custom Strategies via the `strategy` kwarg { #custom-strategies }

The [`Check`](./reference/generated/pandera.api.checks.Check.html) constructor exposes a `strategy`
keyword argument that allows you to define a data synthesis strategy that can
work as a *base strategy* or *chained strategy*. For example, suppose you define
a custom check that makes sure values in a column are in some specified range.

```python
check = pa.Check(lambda x: x.between(0, 100))
```

You can then define a strategy for this check with:

```python
import pandera.strategies.pandas_strategies as st

def in_range_strategy(pandera_dtype, strategy=None):
    if strategy is None:
        # handle base strategy case
        return st.floats(min_value=min_val, max_value=max_val).map(
            # the map isn't strictly necessary, but shows an example of
            # using the pandera_dtype argument
            strategies.to_numpy_dtype(pandera_dtype).type
        )

    # handle chained strategy case
    return strategy.filter(lambda val: 0 <= val <= 10)

check = pa.Check(lambda x: x.between(0, 100), strategy=in_range_strategy)
```

Notice that the `in_range_strategy` function takes two arguments: `pandera_dtype`,
and `strategy`. `pandera_dtype` is required, since this is almost always
required information when generating data. The `strategy` argument is optional,
where the default case assumes a *base strategy*, where the check is specified
as the first one in the list of checks specified at the column- or dataframe- level.

## Defining Custom Strategies via Check Registration

All built-in [`Check`](./reference/generated/pandera.api.checks.Check.html) s are associated with a data
synthesis strategy. You can define your own data synthesis strategies by using
the [extensions API](./extensions.html) to register a custom check function with
a corresponding strategy.

## Defining Custom *Constraint Adapters* { #custom-constraints }

The recommended path for any new check is to write a **constraint
adapter** instead of (or in addition to) a `strategy=` callable. A
constraint adapter takes the check's statistics as keyword arguments
and returns a [`FieldConstraints`](./reference/generated/pandera.strategies.constraints.FieldConstraints.html)
value describing the *intersection of valid values*. pandera's
synthesis layer then merges the adapter's output with sibling
constraints from other checks and lowers the merged result to a single
`hypothesis` strategy — no `.filter` chaining, no rejection sampling.

The `FieldConstraints` value type lets adapters compose:

- Numeric bounds (`min_value`, `max_value`, `exclude_min`,
  `exclude_max`) intersect tightest-wins.
- Membership (`isin`, `notin`, `eq`) is set-intersected.
- String regex patterns (`regex_fullmatch`, `regex_search`) and
  length bounds (`str_min_len`, `str_max_len`, `str_exact_len`)
  combine into a single `from_regex(...)` call where possible.

### Attaching an adapter to a single `Check` instance

For one-off checks the easiest path is the new `constraint=` kwarg on
`Check`:

```python
import pandera.pandas as pa
from pandera.strategies.constraints import FieldConstraints

def positive_lt_constraint(*, value):
    return FieldConstraints(
        min_value=0, max_value=value,
        exclude_min=True, exclude_max=True,
    )

check = pa.Check(
    lambda s: (s > 0) & (s < 5),
    constraint=positive_lt_constraint,
    statistics={"value": 5},
)
```

### Registering an adapter for a custom check

For checks registered with `register_check_method`, pass `constraint=`
alongside the existing `strategy=` arg (you can pass either or both):

```python
from pandera.api.extensions import register_check_method
from pandera.strategies.constraints import FieldConstraints

def my_check_constraint(*, value):
    return FieldConstraints(notin=frozenset(value))

@register_check_method(constraint=my_check_constraint, statistics=["value"])
def not_eq(pandas_obj, *, value):
    return pandas_obj != value
```

### Migration: from `strategy=` to `constraint=`

When a `Check(strategy=fn)` is mixed with built-in checks, pandera now
issues a `DeprecationWarning` of the form:

```
The 'strategy' kwarg on Check(check_fn=..., strategy=<fn>) is being
invoked as a chained strategy because built-in checks are also present
on this column and now produce the merged base strategy in a single
hypothesis call. ...
```

The fix is to write a `FieldConstraints`-returning adapter for the
same check and pass it as `constraint=fn`. The legacy `strategy=`
path keeps working until pandera 1.0; the warning fires at most once
per `(check.name, fn id)` pair.

## Performance Notes

The constraint-aggregation refactor in
([#2322](https://github.com/pandera-dev/pandera/pull/2322)) makes data
generation considerably faster for schemas that mix multiple built-in checks
per column:

- A column with `Check.gt(0) & Check.lt(1_000) & Check.notin([100, 500])`
  used to compose four `.filter(...)` nodes on top of an unbounded
  numeric strategy; it now lowers to a single `from_dtype(min_value=0,
  max_value=1000)` call plus one trailing `notin` filter.
- `Check.str_startswith("foo") & Check.str_endswith("bar")` no longer
  generates random strings and rejects most of them — the patterns are
  structurally merged into a single anchored regex
  (`\A(?:foo).*(?:bar)\Z`) that `hypothesis` drives directly.
- xarray strategies now respect `checks` arguments (they used to be
  silently ignored); the same constraint aggregation machinery powers
  `data_array_strategy` and `dataset_strategy`.

A related follow-up, ([#2614](https://github.com/pandera-dev/pandera/pull/2614)),
fixes regex metacharacters in the `str_startswith` /
`str_endswith` constraint adapters, so prefixes and suffixes that contain
characters with a special meaning in regex (`+`, `(`, `.`, `[`, ...) are matched
literally instead of being treated as a pattern.

## Data Synthesis for xarray and tensordict { #synthesis-xarray }

Multi-dimensional and tensor containers are synthesised through the same
constraint-aggregation machinery as the dataframe backends, so `checks=` on an
xarray schema are honoured rather than ignored:

```python
import pandera.xarray as pxr
from pandera.strategies.xarray_strategies import data_array_schema_strategy

da_schema = pxr.DataArraySchema(
    int,
    checks=[pxr.Check.gt(0), pxr.Check.lt(10)],
    dims=("x",),
)

data_array_schema_strategy(da_schema, size=5).example()
```

`Schema.strategy()` / `Schema.example()` are not defined on xarray schemas.
Instead, pass the schema to the module-level builders
[`data_array_schema_strategy`](./reference/generated/pandera.strategies.xarray_strategies.data_array_schema_strategy.html) and
[`dataset_schema_strategy`](./reference/generated/pandera.strategies.xarray_strategies.dataset_schema_strategy.html), or
specify the array/dataset directly with
[`data_array_strategy`](./reference/generated/pandera.strategies.xarray_strategies.data_array_strategy.html) and
[`dataset_strategy`](./reference/generated/pandera.strategies.xarray_strategies.dataset_strategy.html).

The xarray guide's
[Hypothesis Data Strategies ](./xarray_guide/hypothesis_strategies.html) page covers all
of these in detail, including datasets, low-level element strategies and
Dask-backed arrays.

`pandera.strategies.tensordict_strategies` provides the equivalent entry points
for PyTorch `tensordict` and `tensorclass` objects; see the
[PyTorch guide ](./pytorch_guide/index.html).

## Pluggable Data-Synthesis Backends (Realistic Data) { #synthesis-backends }

*new in 0.37.0
([#2579](https://github.com/pandera-dev/pandera/pull/2579),
[#2580](https://github.com/pandera-dev/pandera/pull/2580))*

The default synthesis path is pure-`hypothesis`: it produces values that are
*valid* under the schema, but which rarely *look like real data*. A
`str_matches` email column yields `"faH3k0x@qMzgLv.xi"` rather than
`"jane.doe@example.com"`.

Pandera supports **pluggable, opt-in synthesis backends**. A thin
`SynthesisBackend` interface sits in front of the value-generating leaf, so a
realistic generator can supply a *better-informed base value* while the merged
`FieldConstraints` are still enforced downstream. The default (no backend) path
is **byte-for-byte unchanged** — synthesis stays pure-`hypothesis` unless you
ask for a backend.

- `synthesis_backend=` selects a backend: `schema.example(synthesis_backend="faker")`.
- Semantic string dtypes such as `pa.Name`, `pa.Email` or `pa.ZipCode` say
  what a string column *means*, so a backend knows it holds names rather than
  zip codes (a bare `str` dtype alone is ambiguous).
- `seed=` makes generation reproducible.
- `PANDERA_SYNTHESIS_BACKEND` selects a default backend globally, so you don't
  have to pass `synthesis_backend=` at every call site.

Backend support was introduced incrementally, one pull request per layer:

| Change | Pull request |
| :----- | :----------- |
| Engine-agnostic value core, `SynthesisBackend` protocol, registry and the built-in Faker backend | [#2579](https://github.com/pandera-dev/pandera/pull/2579) |
| pandas integration, semantic metadata, `seed=` reproducibility, `PANDERA_SYNTHESIS_BACKEND` | [#2580](https://github.com/pandera-dev/pandera/pull/2580) |
| Native polars `strategy()` / `example()` | [#2581](https://github.com/pandera-dev/pandera/pull/2581) |
| Native ibis and datafusion `strategy()` / `example()` | [#2582](https://github.com/pandera-dev/pandera/pull/2582) |
| Native PySpark `strategy()` / `example()` | [#2583](https://github.com/pandera-dev/pandera/pull/2583) |

### Built-in Faker backend

The first production backend ships on
[Faker](https://faker.readthedocs.io/), installed via the optional extra
`pandera[strategy-faker]`:

```bash
pip install 'pandera[strategies,strategy-faker]'
```

```python
import pandera.pandas as pa
from pandera.typing import Series

EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

class CustomerSchema(pa.DataFrameModel):
    name:    Series[pa.Name]        = pa.Field(str_length={"min_value": 2, "max_value": 80})
    email:   Series[pa.Email]       = pa.Field(str_matches=EMAIL_RE)
    phone:   Series[pa.PhoneNumber] = pa.Field(str_length={"min_value": 7, "max_value": 20})
    country: Series[pa.Country]     = pa.Field(isin=["US", "CA", "GB", "MX"])
    age:     Series[int]            = pa.Field(ge=18, le=99)

# Opt-in; the default remains pure-hypothesis.
df = CustomerSchema.example(size=5, synthesis_backend="faker", seed=42)
df[["name", "email", "country", "age"]]
```

`name`/`email`/`phone`/`country` now hold realistic values that still pass
their constraints; `age` has no semantic dtype and falls back to hypothesis
(unchanged). Dropping `synthesis_backend="faker"` reproduces the default
behaviour.

Two details are worth calling out. A semantic dtype is the explicit way to
ask for realistic values, but the Faker backend also infers one narrow case: a
plain `str` column with a `str_matches` check whose pattern is *exactly* the
canonical email regex (`^[^@\s]+@[^@\s]+\.[^@\s]+$`) is treated as an
`pa.Email` column. A semantic dtype always wins over the inference. An
`eq=` check on the field disables Faker for that field, since a provider cannot
honour an arbitrary fixed value.

### Choosing a default backend

`set_config` sets the backend globally, which is convenient once a project has
decided on one:

```python
from pandera import set_config

set_config(synthesis_backend="faker")
```

or via the environment, which needs no code change at all:

```bash
export PANDERA_SYNTHESIS_BACKEND=faker
```

An explicit `synthesis_backend=` argument on `strategy()` / `example()` always
overrides the configured default.

### Reproducibility

`example(..., seed=n)` and `strategy(..., seed=n).example()` reproduce
byte-identical output for a given `(schema, seed, backend)`. Supplying `seed=`
routes value generation through a deterministic, engine-agnostic sampler rather
than hypothesis' own composite strategy:

```python
a = CustomerSchema.example(size=4, synthesis_backend="faker", seed=42)
b = CustomerSchema.example(size=4, synthesis_backend="faker", seed=42)
print("identical:", a.equals(b))
```

Per-column seeds are derived from a stable digest of the column name mixed with
the seed, so adding or removing a column does not reshuffle the values of the
others, and output is identical across processes (`PYTHONHASHSEED` does not
affect it).

Without `seed=`, output differs between calls, as you'd expect. Note that
`seed=` is what makes generation deterministic: hypothesis' own global
`hypothesis.seed(...)` does **not** make a pandas `strategy()` reproducible,
because the composite strategy draws from an unseeded pool.

`synthesis_backend=` without `seed=` still produces realistic values, but the
result is not reproducible.

```note
Reproducibility currently holds for columns whose constraints compile to a
bounded numeric, temporal, membership or plain-string strategy, and for any
schema using a realistic `synthesis_backend`. It does **not** yet hold for a
string column constrained by `str_matches`: the underlying
`hypothesis.strategies.from_regex` generator is not driven by
`hypothesis.seed()`, so the same `seed=` yields different matches on each
call. Until this is fixed, use an explicit `isin=` set or a realistic backend
if you need a reproducible string column.
```

### Semantic dtypes reference { #semantic-reference }

A semantic dtype is a string dtype that also says what its values represent.
It validates exactly like `str`: the meaning only matters for synthesis, and
never affects `validate()`. Use it as the `dtype` of a `Column` or `Index`, or
as the annotation of a `DataFrameModel` field. The dtypes live in
`pandera.dtypes` and work with every backend; the pandas and PySpark APIs
also export them, e.g. `pa.Name`.

| Semantic dtype | Faker provider     |
|----------------|--------------------|
| `Name`         | `f.name()`         |
| `FirstName`    | `f.first_name()`   |
| `LastName`     | `f.last_name()`    |
| `Email`        | `f.email()`        |
| `PhoneNumber`  | `f.phone_number()` |
| `Address`      | `f.address()`      |
| `City`         | `f.city()`         |
| `State`        | `f.state()`        |
| `ZipCode`      | `f.postcode()`     |
| `Country`      | `f.country()`      |
| `Company`      | `f.company()`      |
| `Job`          | `f.job()`          |
| `Currency`     | `f.pricetag()`     |
| `UUID`         | `f.uuid4()`        |

If a semantic dtype is untranslatable or infeasible for the column's
constraints, generation silently falls back to hypothesis. The object-based
API works the same way, and with the other backends too:

```python
schema = pa.DataFrameSchema(
    {
        "customer": pa.Column(pa.Name),
        "zip_code": pa.Column(pa.ZipCode),
    }
)
schema.example(size=3, synthesis_backend="faker", seed=7)
```

```python
import pandera.polars as pl_pa
from pandera import dtypes

class Customer(pl_pa.DataFrameModel):
    customer: dtypes.Name
    zip_code: dtypes.ZipCode

Customer.example(size=3, synthesis_backend="faker", seed=7)
```

### Per-backend synthesis { #synthesis-per-backend }

The engine-agnostic value core gives every backend the same `strategy()` /
`example()` contract and native return types:

| Backend    | `strategy()` / `example()` return | Example |
|------------|-----------------------------------|---------|
| pandas     | `pandas.DataFrame`                | [Basic Usage](#basic-usage) |
| geopandas  | `GeoDataFrame` (pandas-backed)    | [GeoPandas](./geopandas.html) |
| polars     | `polars.DataFrame`                | [Polars](#polars-synthesis) |
| ibis       | `ibis.Table`                      | [Ibis](#ibis-synthesis) |
| datafusion | `datafusion.DataFrame`            | [DataFusion](#datafusion-synthesis) |
| PySpark    | `pyspark.sql.DataFrame`           | [PySpark](#pyspark-synthesis) |

`pandera.pyarrow` schemas do not support synthesis; the narwhals backend used
by PyArrow raises `NotImplementedError` from `strategy()` / `example()`.

#### Polars { #polars-synthesis }

```python
import pandera.polars as pl_pa

polars_schema = pl_pa.DataFrameSchema(
    {
        "a": pl_pa.Column(int, pl_pa.Check.in_range(1, 100)),
        "b": pl_pa.Column(str),
    }
)

polars_schema.example(size=3)
```

#### PySpark { #pyspark-synthesis }

```python
import pandera.pyspark as spark_pa

spark_schema = spark_pa.DataFrameSchema(
    {"a": spark_pa.Column(int, spark_pa.Check.in_range(1, 5))}
)

spark_schema.example(size=3)
```

PySpark synthesises on the driver and materialises with
`spark.createDataFrame`, which is what makes `seed=` reproducible for a
distributed engine. An active `SparkSession` is reused when there is one;
otherwise a local single-threaded session is created for the call.

#### Ibis { #ibis-synthesis }

```python
import pandera.ibis as ibis_pa

ibis_schema = ibis_pa.DataFrameSchema(
    {"a": ibis_pa.Column(int, ibis_pa.Check.in_range(0, 10)), "b": ibis_pa.Column(str)}
)

ibis_schema.example(size=3)
```

#### DataFusion { #datafusion-synthesis }

```python
import pandera.datafusion as df_pa

df_schema = df_pa.DataFrameSchema(
    {"a": df_pa.Column(int, df_pa.Check.in_range(1, 9)), "b": df_pa.Column(str)}
)

df_schema.example(size=3)
```

### Third-party backends

Register a backend either programmatically, with
[`register_synthesis_backend`](./reference/generated/pandera.api.synthesis.register_synthesis_backend.html):

```python
from pandera.api.synthesis import register_synthesis_backend, FieldGenerator

class MyGenerator(FieldGenerator):
    def generate(self, pandera_dtype, constraints, *, semantic=None, seed=None):
        # ``semantic`` is the SemanticType of a semantic dtype, e.g.
        # SemanticType.NAME for a ``pa.Name`` column, otherwise None.
        ...  # return a SearchStrategy, a candidate sequence, or None

class MyBackend:
    name = "my_synth"

    def field_generator(self):
        return MyGenerator()

register_synthesis_backend("my_synth", MyBackend())
```

or declaratively via a packaging entry point, in which case users never have to
import your package to select it:

```toml
[project.entry-points."pandera.synthesis_backends"]
my_synth = "my_pandera_synth:backend"
```

Entry points are discovered lazily: they are only scanned when a requested name
is not already registered, so importing pandera never imports a third-party
backend. Select yours with `schema.example(..., synthesis_backend="my_synth")`
or `PANDERA_SYNTHESIS_BACKEND=my_synth`.

When writing a backend:

- **Pre-check feasibility against `FieldConstraints`** rather than trial and
  error. `FieldConstraints` already holds the merged bounds, membership sets,
  regex patterns and length bounds, so a generator can decide up front whether
  it can honour them.
- **Return `None` rather than produce invalid values.** `None` means "no
  opinion — use the default path", and pandera falls back gracefully.
- **Honour `seed` for reproducibility.** Seed whatever RNG or generator you use
  from the `seed` argument.
- **Don't override an explicit `semantic`** with your own inference: it
  comes from the column's semantic dtype, so treat it as authoritative.

A backend is a structural (duck-typed) protocol, so you never have to inherit
from anything — implement `name` plus the
[`FieldGenerator`](./reference/generated/pandera.api.synthesis.protocol.FieldGenerator.html) method for realistic
field-level values. A second, future capability,
`synthesize(schema, *, reference_data=None, size=None, seed=None)`, is reserved
for whole-table statistical synthesis (the SDV-style tier); backends that don't
implement it simply aren't used for it.

### Synthesis API reference { #synthesis-api }

| Object | Purpose |
| :----- | :------ |
| [`SynthesisBackend`](./reference/generated/pandera.api.synthesis.protocol.SynthesisBackend.html) | Protocol for a named, registered backend |
| [`FieldGenerator`](./reference/generated/pandera.api.synthesis.protocol.FieldGenerator.html)  | Protocol for a field-level realistic generator |
| [`SemanticType`](./reference/generated/pandera.api.synthesis.semantic.SemanticType.html)    | The semantic categories backends receive |
| [`register_synthesis_backend`](./reference/generated/pandera.api.synthesis.register_synthesis_backend.html) | Register a backend by name |
| [`get_synthesis_backend`](./reference/generated/pandera.api.synthesis.get_synthesis_backend.html)     | Resolve a backend by name |
| [`FakerBackend`](./reference/generated/pandera.strategies.faker_strategies.FakerBackend.html) | The built-in `"faker"` backend |
| [`FieldConstraints`](./reference/generated/pandera.strategies.constraints.FieldConstraints.html) | Merged, dtype-agnostic constraints for a field |
| [`SynthesisBackendNotFoundError`](./reference/generated/pandera.errors.SynthesisBackendNotFoundError.html)    | Raised for an unknown backend name |
