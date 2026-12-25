---
title: Try Pandera
description: Learn pandera by running real examples in your browser.
# Run python fences at build time so the page shows output before anything
# runs. Cells that can also run in Pyodide get Run/Edit buttons automatically.
execute: true
---

# Try Pandera

Pandera is an open source framework for precision data testing, built for
data scientists and ML engineers. On this page you'll learn how to:

1. Define pandera schemas for your dataframe-like objects 📦
2. Integrate them into your data pipelines 🔀
3. Make sure your data and data transformation functions are correct ✅

Every code block below is **live**. Press **▶ Run** to execute it, or
**✎ Edit** to change the code and see how pandera reacts. The code runs in
your browser with [Pyodide](https://pyodide.org), so there's nothing to
install, and cells share one Python session, like a notebook.

<div class="pr-runtime"></div>

!!! tip "Prefer a notebook?"

    You can also run this tutorial as a Jupyter notebook in
    [Google Colab](https://colab.research.google.com/github/pandera-dev/pandera/blob/main/docs/source/notebooks/try_pandera.ipynb).
    To use pandera locally, install it with `pip install 'pandera[pandas]'`.

## What are schemas?

Dataframes and dataframe-like objects are structures with expected properties,
or rules, for the data they contain. The people who design or analyze the data
usually know most of these rules, but the dataframe object itself doesn't
enforce them, so some data may break them.

In pandera you write these rules down explicitly as **schemas**. A schema
specifies the types of a dataframe-like object, and you can use it to assert
properties about data at runtime and to parse data into a desired state.

Let's use a practical example. Say we have a dataset of grocery items and
their prices. We can define a schema for it:

```python
import pandas as pd

import pandera.pandas as pa
from pandera.typing import DataFrame, Series


class Schema(pa.DataFrameModel):
    item: Series[str] = pa.Field(isin=["apple", "orange"], coerce=True)
    price: Series[float] = pa.Field(gt=0, coerce=True)
```

The `Schema` class inherits from
[`DataFrameModel`](dataframe_models.md) and defines two fields, `item` and
`price`. For each field, pandera gives you a concise way to specify the
expected data type: `str` for `item` and `float` for `price`.

You can set other properties too. Here we assume there's a specific list of
valid `item`s, and that a `price` must be greater than 0. Pandera
[checks](checks.md) express these constraints. Setting `coerce=True` makes
pandera try to convert values to the declared type before validating them.

## Runtime dataframe value checks

Now we can use `Schema` to validate data passing through a function. The
`add_sales_tax` function below takes the grocery data, calculates the price
after sales tax, and returns a new dataframe with an extra column.

Validation matters here: if a `price` has the wrong data type or isn't greater
than 0, as `Schema` requires, it causes errors or silently corrupts the data in
later steps.

```python
@pa.check_types(lazy=True)
def add_sales_tax(data: DataFrame[Schema]):
    # creates a new column in the data frame that calculates prices after sales tax
    data["after_tax"] = data["price"] + (data["price"] * 0.06)
    return data
```

The [`@pa.check_types`](decorators.md) decorator and the `data: DataFrame[Schema]`
annotation make pandera validate the dataframe input at runtime, before
the body of `add_sales_tax` runs.

The `lazy=True` option tells pandera to check every field before raising a
`SchemaErrors` exception, so you see all the problems at once instead of only
the first one.

With valid data, calling `add_sales_tax` works fine:

```python
valid_data = pd.DataFrame.from_records(
    [{"item": "apple", "price": 0.5}, {"item": "orange", "price": 0.75}]
)

add_sales_tax(valid_data)
```

With invalid data, however, pandera raises a `SchemaErrors` exception:

```python
invalid_data = pd.DataFrame.from_records(
    [{"item": "applee", "price": 0.5}, {"item": "orange", "price": -1000}]
)

try:
    add_sales_tax(invalid_data)
except pa.errors.SchemaErrors as exc:
    display(exc.failure_cases)
```

The `exc.failure_cases` attribute is a dataframe with metadata about each
failure case found during validation:

- Row index `0` has the misspelled value `applee` in the `item` column, which
  failed the `isin(["apple", "orange"])` check.
- Row index `1` has the value `-1000.0` in the `price` column, which failed the
  `gt=0` check.

!!! example "Try it"

    Edit the cell above: fix `applee`, or change the price to `"free"`, and run
    it again to see how the failure cases change.

## In-line validation

You can also validate data in-line by calling a schema's `validate` method,
instead of validating it as part of a function call:

```python
Schema.validate(valid_data)
```

This gives you full flexibility over where you validate data in your code.

## Schemas as data quality checkpoints

With pandera you can use inheritance to describe how a function is supposed
to change the contents of a dataframe.

In the grocery example, say we want to add an expiry date for each `item`, and
validate the data both before AND after adding this field. That means the
schema differs at different points in the program. First, build a second
class that inherits from the original `Schema`:

```python
class Schema(pa.DataFrameModel):
    item: Series[str] = pa.Field(isin=["apple", "orange"], coerce=True)
    price: Series[float] = pa.Field(gt=0, coerce=True)


class TransformedSchema(Schema):
    expiry: Series[pd.Timestamp] = pa.Field(coerce=True)
```

`TransformedSchema` inherits the fields defined in `Schema` and adds an
`expiry` datetime field. Here we only assert that `expiry` has the `Timestamp`
data type.

Now we can write a function that performs the transformation connecting these
two schemas. `transform_data` takes a dataframe and a list of `datetime`s, and
returns the input dataframe with a new `expiry` column holding those values.

```python
from datetime import datetime


@pa.check_types(lazy=True)
def transform_data(
    data: DataFrame[Schema],
    expiry: list[datetime],
) -> DataFrame[TransformedSchema]:
    return data.assign(expiry=expiry)


transform_data(valid_data, [datetime.now()] * valid_data.shape[0])
```

Now every call to `transform_data` validates the `data` argument against
`Schema` *and* the returned dataframe against `TransformedSchema`.

Besides value errors, this also catches bugs in your transformation code.
Look at the buggy code below:

```python
@pa.check_types(lazy=True)
def transform_data(
    data: DataFrame[Schema],
    expiry: list[datetime],
) -> DataFrame[TransformedSchema]:
    return data.assign(expiryy=expiry)  # typo bug: 🐛


try:
    transform_data(valid_data, [datetime.now()] * valid_data.shape[0])
except pa.errors.SchemaErrors as exc:
    display(exc.failure_cases)
```

The `check` column of the `failure_cases` dataframe shows that the built-in
`column_in_dataframe` check failed, because the output dataframe has no
`expiry` column.

Compare the `schema_context` and `column` values here with the invalid-data
examples above: the same error report covers both bad data and bad code.

## Bonus: the object-based API

The examples above use the class-based `DataFrameModel` API. Pandera also has
an object-based API for defining dataframe schemas.

The [`DataFrameModel`](dataframe_models.md) class-based API is close in spirit
to `dataclasses` and `pydantic`, which use Python classes to express complex
data types. The object-based [`DataFrameSchema`](dataframe_schemas.md) API
lets you transform your schema definition on the fly.

Here's the same schema written both ways:

```python
# class-based API
class Schema(pa.DataFrameModel):
    item: Series[str] = pa.Field(isin=["apple", "orange"], coerce=True)
    price: Series[float] = pa.Field(gt=0, coerce=True)


# object-based API
schema = pa.DataFrameSchema(
    {
        "item": pa.Column(
            str, pa.Check.isin(["apple", "orange"]), coerce=True
        ),
        "price": pa.Column(float, pa.Check.gt(0), coerce=True),
    }
)
```

With the object-based API you can add, remove, and update columns, just as
you would with a dataframe:

```python
transformed_schema = schema.add_columns({"expiry": pa.Column(pd.Timestamp)})
schema.remove_columns(["item"])  # remove the "item" column
schema.update_column(
    "price", dtype=int
)  # update the datatype of the "price" column to integer
```

A `DataFrameSchema` validates data just like a `DataFrameModel` subclass does:

```python
schema.validate(valid_data)
```

And like the `check_types` decorator, the `check_io` decorator validates the
inputs and outputs of your functions:

```python
@pa.check_io(data=schema, out=transformed_schema)
def fn(data, expiry):
    return data.assign(expiry=expiry)


fn(valid_data, [datetime.now()] * valid_data.shape[0])
```

### When to use `DataFrameSchema` vs. `DataFrameModel`

The two ways of writing pandera schemas are equivalent. Which one to use comes
down to a few factors:

1. Preference: some developers are more comfortable with one syntax than the
   other.
2. The class-based API enables static type-checking of data with
   [mypy](mypy_integration.md) and integrates well with Python's type hints.
3. The object-based API is good when you want to update your schema
   definition dynamically at runtime.

You can use them interchangeably in your applications.

## What's next?

This page gave you a brief intro to pandera, but there's a lot more it can do
to help you test your data:

- [Create in-line custom checks](checks.md)
- [Register custom checks](extensions.md)
- [Define statistical hypothesis tests](hypothesis.md)
- [Bootstrap schemas with data profiling](schema_inference.md)
- [Synthesize fake data for unit testing](data_synthesis_strategies.md)
- [Scale validation with distributed dataframes](supported_libraries.md)
- [Integrate with the Python ecosystem](integrations.md)
