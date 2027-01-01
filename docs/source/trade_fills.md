---
file_format: mystnb
---

(trade-fills)=

# Catch double-counted trades

Many trade feeds record each trade as two rows, one for the buyer and one for
the seller. Both rows are valid, but summing `price * size` over all of them
counts every trade twice. This tutorial validates the paired rows first, then
validates the one-row-per-trade table used for the sum. It uses made-up rows
and runs without network access.

Install the pandas extra to run the examples:

```bash
pip install 'pandera[pandas]'
```

## Define the two contracts

Assume trades from two venues have already been normalized to these columns:

- `venue`, `market` and `trade_id`: together they identify one trade. Two
  venues can use the same `trade_id` for different trades.
- `side`: `buy` or `sell`.
- `is_taker`: `True` for the order that traded immediately, `False` for the
  resting order it matched. Each trade has one of each.
- `price` and `size`: positive, and equal on both rows of a trade.

`fills` describes the raw rows. Its `unique` key includes `side`, so each trade
can have at most one row per side, and `both_sides_agree` requires both rows to
be there with matching values. `trades` describes the table you add up, so its
key is the trade alone.

```{code-cell} python
import pandas as pd
import pandera.pandas as pa

TRADE = ["venue", "market", "trade_id"]

columns = {
    "venue": pa.Column(str, pa.Check.isin(["venue_a", "venue_b"])),
    "market": pa.Column(str),
    "trade_id": pa.Column(int),
    "side": pa.Column(str, pa.Check.isin(["buy", "sell"])),
    "is_taker": pa.Column(bool),
    "price": pa.Column(float, pa.Check.gt(0)),
    "size": pa.Column(float, pa.Check.gt(0)),
}


def both_sides_agree(df):
    trade = df.groupby(TRADE)
    return (
        trade["side"].transform("nunique").eq(2)
        & trade["is_taker"].transform("sum").eq(1)
        & trade["price"].transform("nunique").eq(1)
        & trade["size"].transform("nunique").eq(1)
    )


fills = pa.DataFrameSchema(
    columns,
    checks=pa.Check(both_sides_agree, name="both_sides_agree"),
    unique=[*TRADE, "side"],
    strict=True,
)
trades = pa.DataFrameSchema(columns, unique=TRADE, strict=True)
```

## Validate, then keep one row per trade

```{code-cell} python
raw = pd.DataFrame(
    [
        ("venue_a", "BTC", 101, "buy", True, 50000.0, 0.2),
        ("venue_a", "BTC", 101, "sell", False, 50000.0, 0.2),
        ("venue_a", "BTC", 102, "sell", True, 49990.0, 0.1),
        ("venue_a", "BTC", 102, "buy", False, 49990.0, 0.1),
        ("venue_b", "BTC", 101, "buy", True, 50010.0, 0.5),
        ("venue_b", "BTC", 101, "sell", False, 50010.0, 0.5),
    ],
    columns=list(columns),
)


def one_row_per_trade(raw_rows):
    valid = fills.validate(raw_rows, lazy=True)
    takers = valid[valid["is_taker"]].reset_index(drop=True)
    return trades.validate(takers, lazy=True)


clean = one_row_per_trade(raw)
print("every row:        ", (raw["price"] * raw["size"]).sum())
print("one row per trade:", (clean["price"] * clean["size"]).sum())
```

Validate before filtering. If the resting row is missing, the taker row still
looks fine on its own. If the taker row is missing, the filter drops the trade
without an error.

Validating the raw rows against `trades` would be a mistake. It reports every
row as a duplicate, although nothing is wrong with them:

```{code-cell} python
try:
    trades.validate(raw, lazy=True)
except pa.errors.SchemaErrors as exc:
    rows = exc.failure_cases["index"].nunique()
    print(f"{rows} of {len(raw)} rows reported")
```

## Read a report with two kinds of failure

Repeat one trade, as a feed can after a reconnect, and make another price
negative. With `lazy=True` both problems arrive in one report:

```{code-cell} python
broken = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)
broken.loc[1, "price"] = -49990.0

try:
    trades.validate(broken, lazy=True)
except pa.errors.SchemaErrors as exc:
    report = exc.message["DATA"]
    print({kind: len(errors) for kind, errors in report.items()})
    cols = ["index", "column", "check", "failure_case"]
    print(exc.failure_cases[cols].to_string(index=False))
```

The report has two errors, but `failure_cases` has seven entries. A joint key
gets one entry per key column for each duplicated row, so rows 0 and 3 take up
six. The index is unique here, so counting distinct `index` values gives three
flagged rows. The report shows both copies of the repeated trade and leaves you
to decide which one to drop.

## What these checks can't tell you

If both rows of a trade are missing, neither schema has anything to flag.
Compare trade counts or volume with the venue's own totals for that.

We also tried it on real data. With the columns converted to this layout and
the venue list changed, the same steps pass on an hour of Bitcoin perpetual
trades from Hyperliquid and Lighter (14:00 to 15:00 UTC on November 10, 2026,
from this [public sample](https://huggingface.co/datasets/0xArchive/hyperliquid-lighter-market-data-sample)):
136,800 raw rows for `fills`, 68,400 taker rows for `trades`.
