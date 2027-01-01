# Pandera–Relflow Interoperability Spec

> **Status:** Draft
> **Author:** pandera maintainers
> **Related work:**
> [relflow](https://www.relflow.ai/latest/) ([relflow/relflow](https://github.com/relflow/relflow)),
> [`specs/generic-dataframe.md`](./generic-dataframe.md),
> [`specs/pytorch-tensordict.md`](./pytorch-tensordict.md),
> [`specs/pluggable-data-synthesis.md`](./pluggable-data-synthesis.md),
> [`specs/derived-columns-and-system-one.md`](./derived-columns-and-system-one.md),
> [#2425](https://github.com/unionai-oss/pandera/issues/2425)

---

## 0. TL;DR

[Relflow](https://www.relflow.ai/latest/) is a featureless predictive modeling framework for relational and nested structured data in which a typed Python schema tree (`rf.Model`, `rf.Schema`, `rf.Branch`, `rf.Leaf`, `rf.Twig`) serves simultaneously as the data contract and the neural architecture blueprint. Its columnar data boundary is Apache Arrow and Polars (`ArrowDataModule`, `PolarsDataModule`, `DuckDBDataModule`, `@rf.preprocess`, `@rf.postprocess`, `model.predict() -> pl.DataFrame`), and its tensorized batch boundary is PyTorch `TensorDict` (`Encoding(tensordict.TensorClass)`).

Pandera and Relflow are complementary:

- **Relflow** owns representation learning, neural topology, five-state value encoding (`valued`, `null`, `padded`, `masked`, `other`), online vocabularies and normalizers, masking, and prediction decoding.
- **Pandera** owns domain and statistical data validation (`Check`, `Hypothesis`, cross-column invariants), lazy error reporting (`SchemaErrors`), training/serving contract enforcement, schema serialization, and synthetic data generation.

This spec designs bidirectional, opt-in interoperability between Pandera and the Relflow data model across four layers:

1. **Core Pandera prerequisite (`pandera.polars`)**: Lift the current restriction on `list[DataFrameModel]` / `List[PanderaSchema]` nested struct-list columns (currently raising `SchemaInitError` in `pandera/api/polars/model.py`), which is the exact physical representation of every Relflow `rf.Branch`.
2. **Bidirectional schema translation (`pandera.relflow`)**:
   - **Relflow → Pandera**: `from_relflow()` compiles an `rf.Model`, `rf.Schema`, `rf.Branch`, or Relflow YAML template into a stratum-aware (`train` / `validate` / `test` / `predict`) `pandera.polars.DataFrameSchema`; `output_schema_from_relflow()` builds the exact Polars schema for `model.predict()` / `model.write()` outputs (`predictions`, `representations`, `inputs`); and `encoded_schema_from_relflow()` builds a `pandera.tensordict.TensorDictSchema` for `model.encode()` batches.
   - **Pandera → Relflow**: `to_relflow_schema()`, `to_relflow_model()`, and `to_relflow_yaml()` compile a `pandera.polars.DataFrameSchema` or `DataFrameModel` (including nested `list[ChildModel]` branches) into a Relflow schema, model, or YAML template, using deterministic type/check inference augmented by opt-in `metadata["relflow"]` annotations (`rf_field`, `rf_branch`).
3. **Runtime pipeline & synthesis integration**: Picklable, stratum-aware `@rf.preprocess` / `@rf.postprocess` validation hooks (`validation_preprocessor`, `validation_postprocessor`), static pre-flight schema compatibility checking (`check_compatibility`), and a synthetic data bridge (`to_synthetic_datamodule`) feeding Pandera strategies directly into `rf.SyntheticDataModule`.
4. **Extensibility**: A leaf-type translator registry (`register_leaf_translator`) so custom `rf.LeafType` and `rf.LeafType.inherit(...)` registrations participate in every direction.

`relflow` remains strictly optional (`pip install "pandera[relflow]"`). Importing `pandera` or `pandera.polars` never imports `relflow` or `torch`.

---

## 1. Motivation

### 1.1 Complementary Boundaries, Not Overlapping Ones

Relflow's schema enforces **Arrow physical type families** and representation-level invariants (e.g., `rf.Number` accepts `int | float`, `rf.Vector` requires fixed `n_dim`, `rf.Enum` rejects undeclared labels, `rf.Coordinates` requires latitude in `[-90, 90]` and longitude in `[-180, 180]`). However, Relflow explicitly delegates domain data quality to upstream preparation:

- **Domain and cross-column invariants are out of scope for Relflow.** `rf.Number` cannot express `amount >= 0`, `days_open <= 365`, `paid_amount <= amount`, or regex formats on strings and media URIs. `rf.Duration(delta=True)` explicitly does not sort or validate monotonicity; out-of-order timestamps silently produce negative gaps.
- **Silent degradation to `State.other` and cropping can hide upstream bugs.** In Relflow, floating-point `NaN` values become `State.other` (ignored during numeric regression), `rf.Set` silently drops `null` and `NaN` members, and bounded branches with `overflow="tail"` or `"head"` silently crop excess records. In production ETL and serving pipelines, teams often want strict validation gates that surface these anomalies as structured `SchemaErrors` before training or inference.
- **Schema duplication causes training–serving drift.** A team using Pandera for ETL/feature-assembly and Relflow for modeling currently defines three parallel contracts by hand:
  1. A Pandera schema for the upstream Polars/Arrow table.
  2. An `rf.Model` / `rf.Branch` hierarchy for Relflow.
  3. Downstream assertions for Relflow's nested `model.predict()` output DataFrame (`predictions.<target>.{state, content, inferred}`, `representations`, `inputs`).
- **Stratum divergence is easy to get wrong.** In Relflow, one model schema governs both supervised splits (`train`, `validate`, `test`, where `predict=True` target leaves must be present) and inference (`predict`, where targets are omitted—or must be forbidden to prevent label leakage—while `retain=(...)` columns like `customer_id` pass through).

### 1.2 End-to-End Motivating Examples

#### Workflow A: Relflow-First (Derive Pandera Validators from an `rf.Model`)

```python
import polars as pl
import relflow as rf
import pandera.polars as pa
import pandera.relflow as prf


class TicketMessage(rf.Branch):
    """One message in a support ticket conversation."""

    author = rf.Category
    body = rf.Text
    minutes_since_previous = rf.Number


class TicketModel(rf.Model):
    """A support ticket and its conversation at triage."""

    product = rf.Category
    priority = rf.Enum("low", "normal", "high")
    messages = TicketMessage(length=64, overflow="tail")
    escalated = rf.Boolean(predict=True)
    hours_to_resolve = rf.Number(predict=True)


# 1. Derive stratum-aware Pandera schemas and layer on domain checks
train_schema = prf.from_relflow(
    TicketModel,
    strata="train",
    reject_other_state=True,  # fail on NaN/inf instead of silently mapping to State.other
    extra_checks={
        "/hours_to_resolve": [pa.Check.ge(0.0)],
        "/messages/minutes_since_previous": [pa.Check.ge(0.0)],
    },
)

predict_schema = prf.from_relflow(
    TicketModel,
    strata="predict",
    forbid_targets=True,  # guard serving against accidental label leakage
    retain={"ticket_id": pa.Column(pl.String, nullable=False, unique=True)},
    extra_checks={
        "/messages/minutes_since_previous": [pa.Check.ge(0.0)],
    },
)

# 2. Validate directly inside Relflow's ArrowDataModule via a picklable preprocessor
data = rf.ArrowDataModule(
    train="tickets/train.parquet",
    validate="tickets/validation.parquet",
    predict="tickets/requests.parquet",
    preprocessor={
        "train": prf.validation_preprocessor(train_schema, lazy=True),
        "validate": prf.validation_preprocessor(train_schema, lazy=True),
        "predict": prf.validation_preprocessor(predict_schema, lazy=True),
    },
    retain={"predict": ("ticket_id",)},
)

# 3. Validate model.predict() output against Relflow's exact output contract + business rules
output_schema = prf.output_schema_from_relflow(
    TicketModel,
    retain={"ticket_id": pa.Column(pl.String, nullable=False)},
    extra_checks={
        "/hours_to_resolve": [pa.Check.ge(0.0)],
    },
)

model = TicketModel(preset="small")
model.fit(data, preset="small")

# Streaming batch inference: attach postprocessor to rf.Writer
writer = rf.Writer(
    "tickets/predictions/run-001",
    postprocessor=prf.validation_postprocessor(output_schema, lazy=True),
)
model.predict(datamodule=data, callbacks=[writer], return_predictions=False)

# Or direct in-memory inference: pass postprocess= directly
requests_df = pl.read_parquet("tickets/requests.parquet")
preds: pl.DataFrame = model.predict(
    requests_df,
    preprocess=prf.validation_preprocessor(predict_schema, lazy=True),
    postprocess=prf.validation_postprocessor(output_schema, lazy=True),
    retain=("ticket_id",),
)
```

#### Workflow B: Pandera-First (Compile a `DataFrameModel` to Relflow)

```python
from typing import Literal, Optional
import pandera.polars as pa
import pandera.relflow as prf
import relflow as rf


class Order(pa.DataFrameModel):
    """One historical order known at cutoff."""

    amount: float = pa.Field(ge=0.0)
    category: str = pa.Field(metadata=prf.rf_field(rf.Category))
    days_ago: float = pa.Field(ge=0.0)


class Customer(pa.DataFrameModel):
    """Decision-time customer snapshot."""

    customer_id: str = pa.Field(
        unique=True,
        metadata=prf.rf_field(ignore=True),  # excluded from model, suggested for retain=
    )
    plan: Literal["free", "pro", "enterprise"]
    days_since_signup: float = pa.Field(ge=0.0)
    orders: list[Order] = pa.Field(
        metadata=prf.rf_branch(length=32, overflow="tail"),
    )
    returns_in_30d: Optional[bool] = pa.Field(
        metadata=prf.rf_field(predict=True),
    )


# Build an rf.Model or emit a Relflow YAML template from the Pandera contract
model: rf.Model = prf.to_relflow_model(Customer, preset="small", batch_size=128)
yaml_str: str = prf.to_relflow_yaml(Customer, preset="small")

# Generate synthetic data obeying BOTH Pandera checks and Relflow's Arrow schema
synth_data: rf.SyntheticDataModule = prf.to_synthetic_datamodule(
    Customer,
    train_rows=512,
    validate_rows=128,
    seed=42,
)
model.fit(synth_data, preset="small", max_epochs=1)
```

---

## 2. Relflow Data Model Primer

This section summarizes the Relflow data model concepts relevant to interoperability (verified against `relflow` `main` and [relflow.ai/latest](https://www.relflow.ai/latest/)).

### 2.1 Schema Tree AST

A Relflow model owns a serializable Pydantic tree rooted at `rf.Schema`:

| Relflow Construct | Role | Physical Arrow / Polars Shape |
|---|---|---|
| `rf.Schema` | Root container holding `d_model`, `n_heads`, `fields: Branch`, plus computed views (`requests`, `active_requests`, `twigs`, `branches`, `tasks`, `roles`, `objectives`, `decodes`, `embed`, `shapes`) | Top-level `pa.Table` / `pa.RecordBatch` / `pl.DataFrame` (1 row = 1 root observation) |
| `rf.Branch` | Repeated nested object collection (arbitrary nesting depth). The anonymous root is a singleton at `/`; child branches represent 1-to-0..n relations with `length`, `overflow` (`"tail"`, `"head"`, `"error"`, `"random"`), `fieldwise`, `mixer` (`Transformer` / `Conv` / `None`), `causal`, `reduction` (`Attention` / `Mean` / `None`), `predict`, `hide`, `ablate`, `task`, `query`. `Branch.chronological(...)` builds an ordered time-series branch (`fieldwise=False, mixer=Conv(), causal=True`). | `pa.list_(pa.struct([...]))` / `pl.List(pl.Struct([...]))` |
| `rf.Leaf` (`rf.RequestBase`) | Typed data field emitting one embedding per observation. Common options: `active`, `query`, `nullable` (default `True`), `predict`, `hide`, `ablate`, `task`, `embed`, `weight`, `pooling`, `description`. | One or more scalar or list Arrow columns resolved via `leaf.queries()` |
| `rf.Twig` (e.g. `rf.Index`) | Non-embedded structural node that shapes its parent branch without becoming a token, target, or decoded output. `rf.Index(query=..., granularity=...)` positions records in rotary attention by integer/date/timestamp differences. At most one per child branch; forbidden on root; non-null on every retained record. | One non-null scalar column (`int`, `date`, or `timestamp`) inside its branch |

### 2.2 Heritage Addresses and Query Resolution

Every node has a canonical path-like `Address` relative to the root (`/`), such as `/product`, `/messages`, `/messages/body`.

By default, a leaf or twig reads the member with its own bound name in its enclosing record. Explicit `query` overrides this using Relflow's node-relative query language (`relflow.data.query`):

- **Simple rename**: `query="source_col"` reads `source_col` in the current record.
- **Nested struct member**: `query="meta.price"` traverses a non-repeated `Struct` column inside the current record.
- **Multi-column queries**: `query=("start_at", "end_at")` (used by `rf.Duration`) or `query=("dest_lat", "dest_lon")` (used by `rf.Coordinates`).
- **Ancestor references**: `../reviewed_at` or absolute `/reviewed_at` inside a child branch broadcasts a parent/ancestor record's column down to each child record.
- **Shared source columns**: Multiple leaves or a twig + leaf can query the same physical column (e.g. `recorded_at = rf.Index(granularity="hours")` alongside `dow = rf.Period("day_of_week", query="recorded_at")`).
- **Advanced steps**: `Query` also parses list traversal (`[*]`), positional index (`[0]`), slices (`[0:4]`), and literal map-key lookup (`["key"]`).

### 2.3 Five-State Value Semantics

Every Relflow leaf separates **state** from **content**, assigning every observation one of five `rf.State` enum values:

| `rf.State` | Meaning | Arrow / Polars Equivalent |
|---|---|---|
| `valued` | Observed and usable for modeling | Non-null, valid value |
| `null` | Missing value (`None` / Arrow null) | Arrow/Polars `null` |
| `padded` | No collection item at this padded tensor slot | Produced during branch batching (not present in raw tables) |
| `masked` | Observed value intentionally withheld for supervision/reconstruction (`predict=True`, `hide=...`, `task=rf.reconstruct(...)`) | Present in training/eval tables; omitted in prediction tables |
| `other` | Non-null value unusable for modeling (e.g. float `NaN`; `inf` in `Quantile`/`Vector`/`Coordinates`) | IEEE-754 `NaN` / `±inf` |

### 2.4 Data Flow Across Stages

```mermaid
flowchart LR
    A["Prepared Arrow / Polars / Parquet\n(ArrowDataModule, PolarsDataModule, DuckDBDataModule)"]
    B["@rf.preprocess\n(eager pl.DataFrame)\n[Pandera Input Gate]"]
    C["Query & Leaf Encoding\nmodel.encode() -> Encoded\n(Arrow metadata + TensorDict)\n[Pandera TensorDict Gate]"]
    D["Relflow Neural Forward Pass\n(Embedders -> Branch Encoders -> Decoders)"]
    E["model.write()\n(predictions, representations, inputs)"]
    F["@rf.postprocess\n(eager pl.DataFrame)\n[Pandera Output Gate]"]
    G["pl.DataFrame / rf.Writer\n(Parquet or Arrow IPC) / rf.Deployment"]

    A --> B --> C --> D --> E --> F --> G
```

### 2.5 Built-in Leaf Types and Contracts

All 17 built-in leaf types registered in `relflow.leaves.builtin` plus the `rf.Index` twig:

| Leaf / Twig | `LeafType.types` | `lists` | `queries` | Input Semantic Rules | Decoded Output `content` Arrow Type (`output()`) |
|---|---|---|---|---|---|
| `rf.Number` | `(int \| float,)` | `False` | `1` | Integers within `±2^53`; `NaN` → `other`; `±inf` valued but excluded from loss | `pa.float64()` (non-null) |
| `rf.Quantile` | `(int \| float,)` | `False` | `1` | `NaN` and `±inf` → `other` | `pa.float64()` (nullable) |
| `rf.Ordinal` | `(int,)` (or declared scalar type when `values` set) | `False` | `1` | With `values=(...)`: exact match to declared unique labels (no strip/case folding). Without `values`: integers within `±2^53` only (rejects bool/float/str) | `pa.int64()` (no `values`) or Arrow type of `values` |
| `rf.Boolean` | `(bool,)` | `False` | `1` | `True`/`False` or `null` | `struct<probability: float32>` |
| `rf.Category` | `(bool, int, float, str, bytes)` | `False` | `1` | Single compatible scalar family per column; float `NaN` → `other`; optional `strip`/`cased` on `str` | `struct<value: large_string, probability: float32[, topk: list<struct<value, probability>>]>` |
| `rf.Enum` | `(bool, int, float, str, bytes)` | `False` | `1` | Every non-null value must match declared `values` (after optional `strip`/`cased`); unknown values raise | `struct<value: large_string, probability: float32[, topk: list<struct<value, probability>>]>` |
| `rf.Set` | `(bool, int, float, str, bytes)` | `True` | `1` | List of scalar labels (one compatible family); empty list = valued empty set; null list = `null`; null/`NaN` elements dropped | `list<struct<value: large_string, probability: float32>>` |
| `rf.Hash` | `(int, str, bytes)` | `False` | `1` | Deterministic salted hash lanes; no vocabulary | None (fingerprint reconstruction only; `embed=True` emits `representations`) |
| `rf.Group` | `(bool, int, float, str, bytes)` | `False` | `1` | Learned latent group routing (`n_groups`); float `NaN` → `other` | `struct<value: int32, probability: float32>` (state-only reconstruction) |
| `rf.Period` | `(str \| date \| datetime,)` | `False` | `1` | Selected calendar parts (`day_of_week`, `month_of_year`, etc.); optional `pattern` for string parsing | None (cyclical input representation) |
| `rf.Duration` | `(str \| date \| datetime,)` (via `start`/`end` endpoints; inherits `Number`) | `False` | `slice(0, 3)` | 0, 1, or 2 timestamp queries (relative, `../`, or `/...`); `delta=True` computes sequential gap within branch | Inherits `Number` (`pa.float64()`) if target |
| `rf.Text` | `(str,)` | `False` | `1` | UTF-8 string; empty string is valued; frozen HF encoder | None (input context / frozen embedding) |
| `rf.Image` | `(str,)` | `False` | `1` | Local path or object-store URI (`base` prefix optional); empty string raises | None (input context) |
| `rf.Audio` | `(str,)` | `False` | `1` | Local path or object-store URI (`base` prefix optional); empty string raises | None (input context) |
| `rf.Video` | `(str,)` | `False` | `1` | Local path or object-store URI (`base` prefix optional); empty string raises | None (input context) |
| `rf.Vector` | `(int \| float,)` | `True` | `1` | Fixed `n_dim > 0` non-null numeric elements per valued vector; wrong length or null element raises; `NaN`/`inf` → `other` | `fixed_size_list<element: float32>[n_dim]` |
| `rf.Coordinates` | `(int \| float,)` (inherits `Vector`) | `True` (1-query) / `False` (2-query) | `(1, 2)` | `[lat, lon]` pair or 2 scalar queries `(lat, lon)`; `lat ∈ [-90, 90]`, `lon ∈ [-180, 180]`; partial null → `null`; `NaN`/`inf` → `other` | `fixed_size_list<element: float64>[2]` |
| `rf.Index` *(Twig)* | `(int, date \| datetime)` | `False` | `1` | Child branch only (max 1 per branch); **non-null** on every retained record; `granularity` only valid for date/timestamp | None (structural rotary position) |

Every decoded target column in `model.predict()` wraps the leaf's `content` alongside `state` and `inferred`:

```text
predictions: Struct({
    <target_leaf>: Struct({
        state: Struct({
            valued: Float32,
            null: Float32,
            padded: Float32,
            masked: Float32,
            other: Float32,
        }),
        content: <leaf output content type>,
        inferred: Boolean,
    }),
    <target_branch>: List(Struct({
        <nested_target_leaf>: Struct({state, content, inferred}),
        ...
    })),
})
representations: List(Struct({          # present when any node has embed=True
    path: List(String),
    parents: List(Int64),
    output_index: Int64,
    embedding: Array(Float32, d_model),
}))
inputs: Struct({                        # present when retain is non-empty
    <retained_col>: <source dtype>,
    ...
})
```

---

## 3. Current State of Pandera & Gaps to Close First

Auditing Pandera `main` reveals four concrete gaps that directly affect Relflow interoperability:

### 3.1 `list[DataFrameModel]` / `List[PanderaSchema]` Is Not Supported (Blocker)

In `pandera/engines/polars_engine.py` (`PanderaSchema`, lines 781–906), Pandera supports composing a nested `DataFrameSchema` or `DataFrameModel` as a **single** `pl.Struct` column (`foo: Foo`). However, `pandera/api/polars/model.py` (lines 74–86) explicitly rejects a **list** of nested models:

```python
if (
    annotation.origin is list
    and inspect.isclass(annotation.arg)
    and issubclass(annotation.arg, DataFrameModel)
):
    raise SchemaInitError(
        f"Error while parsing field '{field_name}': nesting a "
        f"DataFrameModel inside a list (`{annotation.raw_annotation}`) "
        "is not yet supported. Only a single nested "
        "DataFrameModel/DataFrameSchema per struct column is "
        "currently supported, e.g. `foo: Foo` instead of "
        "`foos: List[Foo]`."
    )
```

Every `rf.Branch` in Relflow is physically a `List(Struct(...))` (and branches nest recursively, e.g. `Account -> Claims -> LineItems`). Supporting `List[PanderaSchema]` / `list[DataFrameModel]` in `pandera.polars` is therefore **Phase 1 and a high-value core Pandera improvement independently of Relflow**.

### 3.2 `pandera.pyarrow` and `narwhals` Backend Nested Validation Gaps

- `pandera/api/pyarrow/container.py` validates `pa.Table` (not `pa.RecordBatch`) via `pandera/backends/narwhals/` and `narwhals_engine`.
- As documented in `tests/polars/test_polars_nested_model.py` and `specs/generic-dataframe.md` §2.3, the narwhals backend does not yet implement column-level coercion (`auto_coerce=True` dtypes such as `PanderaSchema`) or `pl.Enum` validation.
- Meanwhile, Relflow's own preprocessing, postprocessing, and prediction APIs (`@rf.preprocess`, `@rf.postprocess`, `model.predict()`) all operate natively on eager `pl.DataFrame`, and `pa.Table` / `pa.RecordBatch` convert to Polars zero-copy via `pl.from_arrow()`.

**Decision:** Target **`pandera.polars`** as the primary validation backend in Phases 1–2 (supporting `pa.Table` and `pa.RecordBatch` inputs via a thin zero-copy Arrow adapter), and add native `pandera.pyarrow` / `pandera.dataframe` support in Phase 3 once the narwhals backend supports column-level nested validation.

### 3.3 Rigid Single-Dtype Matching vs. Relflow Arrow Type Families

In Pandera Polars, `pa.Column(pl.Float64)` rejects an `Int64` or `Float32` column unless `coerce=True` casts it. In Relflow, `rf.Number` natively accepts *any* integer or floating-point Arrow type (`Int8`..`Int64`, `UInt8`..`UInt64`, `Float32`, `Float64`), and `rf.Category` accepts *any* single scalar family (`bool`, `int`, `float`, `str`, or `bytes`). Forcing `coerce=True` during validation would unnecessarily allocate copied buffers on streaming Arrow/Polars batches.

**Decision:** Introduce lightweight **family dtypes** in `pandera.relflow` (subclasses of `polars_engine.DataType` whose `check()` matches the exact Polars/Arrow type family permitted by Relflow's `LeafType.accepts()`), alongside an `exact_dtypes` / `coerce=True` option when strict physical types are desired.

### 3.4 Non-String Enums and `NaN` vs. `Null`

- Polars `pl.Enum` only supports string categories (`pandera/engines/polars_engine.py:281-292`), whereas Relflow's `rf.Enum` and `rf.Ordinal(values=...)` allow `str`, `int`, `float`, `bool`, or `bytes`, and accept plain `pl.String` columns (not only `pl.Enum`-typed columns).
- In Polars/Arrow, `null` and floating-point `NaN` are distinct; `nullable=False` checks only `null`, whereas Relflow maps `NaN` to `State.other`.

Both differences are addressed explicitly in §6.3.

---

## 4. Design Principles & Proposed Module Layout

### 4.1 Design Principles

1. **Zero core dependency.** `relflow` and `torch` are never imported unless the user explicitly imports `pandera.relflow`. Installable via `pip install "pandera[relflow]"`.
2. **Return standard Pandera schemas.** `from_relflow()` and `output_schema_from_relflow()` return ordinary `pandera.polars.DataFrameSchema` objects (and `encoded_schema_from_relflow()` returns an ordinary `pandera.tensordict.TensorDictSchema`). Users immediately inherit `.add_columns()`, `.update_column()`, `.validate(lazy=True)`, `.to_yaml()`, `.example()`, and `@pa.check_types` with zero wrapper lock-in.
3. **Namespaced metadata for lossless round-trip.** Relflow-specific modeling intent (`predict`, `hide`, `task`, `length`, `overflow`, `mixer`, `reduction`, `preset`, etc.) lives under `metadata["relflow"]` on `Column`, `Field`, and `DataFrameSchema` / `Config`—leaving Pandera's core `Column` and `Field` signatures untouched.
4. **Stratum-awareness is first-class.** Every input schema generator and runtime preprocessor understands Relflow's four splits (`train`, `validate`, `test`, `predict`).
5. **Streaming & multiprocessing safe.** Preprocessors and postprocessors preserve Relflow's `scope="partition"` streaming execution and are picklable across `spawn`/`forkserver` worker processes (`num_workers > 0`).
6. **Extensible by construction.** Third-party `rf.LeafType` registrations plug into translation via a public registry mirroring Relflow's own `LeafType` registry.

### 4.2 Module Layout

```text
pandera/
├── engines/
│   └── polars_engine.py          # Phase 1: ListPanderaSchema + Engine.dtype(list[Model])
├── api/
│   └── polars/
│       └── model.py              # Phase 1: allow `list[ChildModel]` annotations
├── strategies/
│   └── polars_strategies.py      # Phase 1: synthesis for PanderaSchema & ListPanderaSchema
└── relflow/                      # Phase 2–3: optional `pandera[relflow]` integration
    ├── __init__.py               # Public entry point (`import pandera.relflow as prf`)
    ├── _typing.py                # StrataLiteral, RelflowSource, error classes
    ├── dtypes.py                 # Arrow/Polars type-family dtypes (NumericFamily, LabelFamily, ...)
    ├── metadata.py               # RelflowFieldMeta, RelflowBranchMeta, rf_field(), rf_branch()
    ├── registry.py               # LeafTranslator protocol + register_leaf_translator()
    ├── builtin_translators.py    # Translators for all 17 built-in leaf types + rf.Index
    ├── query_resolver.py         # Node-relative query graph (`query=`, `../`, multi-query, shared cols)
    ├── from_relflow.py           # from_relflow(), output_schema_from_relflow(), encoded_schema_from_relflow()
    ├── to_relflow.py             # to_relflow_schema(), to_relflow_model(), to_relflow_yaml()
    ├── pipeline.py               # validation_preprocessor(), validation_postprocessor(), check_relflow_io()
    ├── synthesis.py              # to_synthetic_datamodule(), example_batch()
    └── compat.py                 # check_compatibility(), CompatibilityReport, CompatibilityIssue
```

### 4.3 Public Entry Point (`pandera/relflow/__init__.py`)

```python
__all__ = [
    # Translation: Relflow -> Pandera
    "from_relflow",
    "output_schema_from_relflow",
    "encoded_schema_from_relflow",
    # Translation: Pandera -> Relflow
    "to_relflow_schema",
    "to_relflow_model",
    "to_relflow_yaml",
    # Metadata helpers
    "rf_field",
    "rf_branch",
    "RelflowFieldMeta",
    "RelflowBranchMeta",
    "RelflowModelMeta",
    # Pipeline & synthesis
    "validation_preprocessor",
    "validation_postprocessor",
    "to_synthetic_datamodule",
    # Compatibility & diagnostics
    "check_compatibility",
    "CompatibilityReport",
    "CompatibilityIssue",
    # Extension registry
    "LeafTranslator",
    "register_leaf_translator",
    # Type-family dtypes
    "NumericFamily",
    "IntegerFamily",
    "LabelFamily",
    "HashableFamily",
    "TemporalFamily",
    # Errors
    "RelflowTranslationError",
    "RelflowCompatibilityError",
]
```

---

## 5. Phase 1 Prerequisite: Nested `List[PanderaSchema]` in `pandera.polars`

Before building `pandera.relflow`, `pandera.polars` must support repeated nested record collections (`pl.List(pl.Struct(...))`) validated by a child `DataFrameSchema` or `DataFrameModel`.

### 5.1 Public Syntax

Both declarative (`DataFrameModel`) and functional (`DataFrameSchema`) APIs work seamlessly and compose to arbitrary depth:

```python
import polars as pl
import pandera.polars as pa
from pandera.engines import polars_engine as pe


class LineItem(pa.DataFrameModel):
    sku: str
    qty: int = pa.Field(gt=0)


class Order(pa.DataFrameModel):
    amount: float = pa.Field(ge=0.0)
    items: list[LineItem] = pa.Field(nullable=False)  # nested 2 levels deep


class Customer(pa.DataFrameModel):
    customer_id: str
    orders: list[Order] = pa.Field(nullable=True)  # null list allowed; empty [] always allowed


# Equivalent functional API
customer_schema = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(pl.String),
        "orders": pa.Column(
            pe.ListPanderaSchema(Order.to_schema()),  # or pe.List(pe.PanderaSchema(...))
            nullable=True,
        ),
    }
)
```

### 5.2 Engine Representation (`polars_engine.py`)

Extend `polars_engine.py` alongside `PanderaSchema`:

- Add `ListPanderaSchema(DataType)` with `auto_coerce = True`, storing `schema: PolarsDataFrameSchema` and `type = pl.List(pl.Struct(PanderaSchema._struct_fields(schema)))`.
- Allow `polars_engine.List(inner=PanderaSchema(child_schema))` to return `ListPanderaSchema(child_schema)` (or delegate directly) so users writing `pe.List(pe.PanderaSchema(child))` get the exact same behavior.
- In `Engine._as_nested_schema()` / `Engine.dtype()`, recognize `list[ChildModel]` (and `typing.List[ChildModel]`) and resolve it to `ListPanderaSchema(ChildModel.to_schema())`.
- In `pandera/api/polars/model.py`, replace the `SchemaInitError` guard at lines 74–86 with resolution through `pe.Engine.dtype(annotation.raw_annotation)`, preserving the `ListPanderaSchema` instance just as lines 94–99 currently preserve `PanderaSchema`.

### 5.3 Validation Semantics & Error Attribution

`ListPanderaSchema.coerce(data_container)` must respect four invariants that match both Polars and Relflow:

1. **Null list vs. empty list distinction.**
   - A `null` list entry (`None`) is governed by the outer `Column.nullable` flag.
   - An empty list (`[]`) is a **valid non-null collection** even when `nullable=False`. It contributes zero child rows to inner validation.
   - If the outer column has `0` rows or every row is `null`/`[]`, `check()` still verifies the structural `pl.List(pl.Struct(...))` dtype so missing or wrongly typed inner struct fields are caught even on empty batches.
2. **Null struct elements inside a non-null list.**
   - By default, `element_nullable: bool = False` (rejects `[None]` inside a `list[Order]`), configurable via `ListPanderaSchema(schema, element_nullable=True)` (matching Relflow's `null` record slots when sparse struct lists appear).
3. **Parent & child index tracking.**
   - Attach `__pandera_parent_idx__ = pl.int_range(pl.len())`, filter non-null and non-empty lists, add `__pandera_child_idx__ = pl.int_ranges(pl.col(col).list.len())`, `explode([col, "__pandera_child_idx__"])`, `unnest(col)`, and recursively run `self.schema.validate(child_lf, lazy=True)`.
   - On `SchemaErrors`, map each failing child row's local index back to `(parent_idx, child_idx)` so:
     - `passed_mask` on the parent frame marks the exact failing parent rows (required for `drop_invalid_rows=True` and lazy failure reporting).
     - `ParserError` / `SchemaErrors` carries the structured path (e.g., `orders[2].amount`) in its error message and `failure_cases`.
4. **Coercion propagation.**
   - When the child schema has `coerce=True` (or nested `ListPanderaSchema` / `PanderaSchema` children), coerced child columns are re-packed via `pl.struct(...)` and `group_by("__pandera_parent_idx__", maintain_order=True).agg(...)`, then left-joined back onto the parent row index so null lists and empty lists are preserved verbatim (never collapsed into `null` or `[null]`).

### 5.4 Built-in List Length Check

Add a Polars built-in check `Check.list_length(min_value=None, max_value=None)` (or expression helper) using `pl.col(key).list.len().is_between(min_value, max_value)` (ignoring null lists when `nullable=True`). This is used directly by `from_relflow()` for bounded branches (`overflow="error"`) and `rf.Vector(n_dim=...)`, and is broadly useful for Polars users.

---

## 6. Relflow → Pandera Translation

### 6.1 `from_relflow()` API

```python
def from_relflow(
    source: rf.Model | type[rf.Model] | rf.Schema | rf.Branch | type[rf.Branch] | str | Path,
    *,
    strata: Literal["train", "validate", "test", "predict"] | rf.Strata = "train",
    backend: Literal["polars", "pyarrow"] = "polars",
    strict: bool | Literal["filter"] = False,
    forbid_targets: bool = False,
    retain: Sequence[str] | Mapping[str, Column] = (),
    include_inactive: bool = False,
    enforce_branch_overflow: bool = True,
    reject_other_state: bool = False,
    enforce_int53_bounds: bool = True,
    prefer_polars_enum: bool = False,
    strict_queries: bool = False,
    coerce: bool = False,
    extra_checks: Mapping[str, Check | Sequence[Check]] | None = None,
    name: str | None = None,
) -> pa.DataFrameSchema:
    ...
```

**Accepted `source` inputs:**

- An instantiated `rf.Model` (reads `model.schema`).
- An `rf.Model` subclass (e.g. `TicketModel` — introspects its declared `Schema` without instantiating PyTorch weights or downloading Hugging Face encoders!).
- An `rf.Schema` instance.
- An `rf.Branch` instance or subclass (translates a single branch subtree into a standalone `DataFrameSchema` for validating that child table *before* nesting!).
- A `str | Path` pointing to a Relflow YAML template (parsed via `relflow.schema.template.read()` without constructing torch modules).

> **Important implementation detail:** Inspecting a `type[rf.Model]` class or YAML template must **not** instantiate `torch.nn.Module` embedders or trigger Hugging Face model downloads (`rf.Text`, `rf.Image`, `rf.Audio`, `rf.Video`). Translation operates purely on Relflow's lightweight Pydantic schema tree (`rf.Schema` / `rf.Branch` / `rf.Leaf` / `rf.Twig`).

### 6.2 Stratum-Aware Schema Rules

Relflow's `Schema.roles` and `Schema.active_requests` determine which leaves are inputs vs. supervised targets. `from_relflow()` maps `strata` to column requirements as follows:

| Node Role | `train` / `validate` / `test` | `predict` (`forbid_targets=False`) | `predict` (`forbid_targets=True`) |
|---|---|---|---|
| Context leaf (`predict=False, active=True`) | `required=True` | `required=True` | `required=True` |
| Supervised target leaf (`predict=True, active=True`) | `required=True` | `required=False` (validated if present) | Omitted from columns + root check forbidding the column name (label-leakage guard) |
| Self-supervised leaf (`task=rf.reconstruct(...)`, `predict=False`) | `required=True` | `required=True` | `required=True` |
| `rf.Branch` containing context leaves | `required=True`, child columns per above | `required=True`, child columns per above | `required=True`, target child fields forbidden |
| `rf.Branch(predict=True)` where *all* descendants are targets | `required=True`, all child targets `required=True` | `required=True` (collection length defines prediction slots!), child targets `required=False` | `required=True`, child targets forbidden (empty/skeleton structs valid) |
| `rf.Index` twig on child branch | `required=True`, `nullable=False` | `required=True`, `nullable=False` | `required=True`, `nullable=False` |
| Inactive leaf (`active=False`) | Omitted (unless `include_inactive=True`, then `required=False`) | Omitted | Omitted |
| `retain` columns | Added as `required=True` (with supplied `Column` or untyped `Column(dtype=None, nullable=True)`) | Added as `required=True` | Added as `required=True` |

Default `strict=False` matches Relflow's permissive source tables (which routinely include primary keys like `customer_id` or extra columns outside the model schema).

### 6.3 Leaf-Type Translation Matrix (All 17 Built-ins + `rf.Index`)

#### Type-Family Dtypes (`pandera/relflow/dtypes.py`)

To avoid rejecting valid Arrow/Polars columns without forcing copies via `coerce=True`, `pandera.relflow.dtypes` registers lightweight `polars_engine.DataType` subclasses whose `check(pandera_dtype)` validates membership in the exact Relflow terminal family:

| Family Dtype | Accepted Polars / Arrow Physical Types | Matches Relflow `LeafType.types` |
|---|---|---|
| `NumericFamily` | `Int8..Int64`, `UInt8..UInt64`, `Float32`, `Float64` | `(int \| float,)` |
| `IntegerFamily` | `Int8..Int64`, `UInt8..UInt64` (excludes `Boolean`, `Float*`) | `(int,)` |
| `LabelFamily` | Any single scalar type in `{Boolean, Int*, UInt*, Float*, String/Utf8, Categorical, Enum, Binary}` | `(bool, int, float, str, bytes)` |
| `HashableFamily` | Any single type in `{Int*, UInt*, String/Utf8, Binary}` | `(int, str, bytes)` |
| `TemporalFamily` | `Date`, `Datetime` (any unit/tz), `String/Utf8` | `(str \| date \| datetime,)` |
| `IndexFamily(granularity=None)` | If `granularity is None`: `Int*`, `UInt*`, `Date`, `Datetime`. If `granularity is not None`: `Date`, `Datetime` only. | `rf.Index` contract |

When `coerce=True` is requested on `from_relflow()`, family dtypes delegate to sensible canonical targets (`Float64`, `Int64`, `String`, `Datetime`), while `coerce=False` (the default) performs zero-copy dtype checking.

#### Per-Leaf Translation Rules

| Relflow Node | Pandera `Column` Dtype | Nullability | Default Checks | Extra Checks When `reject_other_state=True` |
|---|---|---|---|---|
| `rf.Number` | `NumericFamily` | `leaf.nullable` | If integer dtype and `enforce_int53_bounds`: `in_range(-2**53, 2**53)` | `not_nan` (and optional `is_finite`) |
| `rf.Quantile` | `NumericFamily` | `leaf.nullable` | — | `is_finite` (rejects `NaN` and `±inf`) |
| `rf.Ordinal(values=None)` | `IntegerFamily` | `leaf.nullable` | If `enforce_int53_bounds`: `in_range(-2**53, 2**53)` | — |
| `rf.Ordinal(values=V)` | `pl.Enum(V)` if `prefer_polars_enum` and all `str`, else scalar dtype of `V` | `leaf.nullable` | Exact `Check.isin(V)` (case/whitespace sensitive) | `not_nan` if `V` is `float` |
| `rf.Boolean` | `pl.Boolean` | `leaf.nullable` | — | — |
| `rf.Category` | `LabelFamily` | `leaf.nullable` | — | `not_nan` if floating-point |
| `rf.Enum(*V, strip=s, cased=c)` | `pl.Enum(V)` if `prefer_polars_enum and all_str and not s and c`, else scalar dtype of `V` | `leaf.nullable` | `Check.isin(V)` (applying `.str.strip()` / `.str.to_lowercase()` before membership check when `strip=True` / `cased=False`) | `not_nan` if `V` is `float` |
| `rf.Set` | `pl.List(LabelFamily)` | `leaf.nullable` (applies to outer list; `[]` is valid) | — | No `null` or `NaN` elements inside non-null lists |
| `rf.Hash` | `HashableFamily` | `leaf.nullable` | — | — |
| `rf.Group` | `LabelFamily` | `leaf.nullable` | — | `not_nan` if floating-point |
| `rf.Period(*parts, pattern=p)` | `TemporalFamily` | `leaf.nullable` | If column is `String` and `pattern` is set: check every non-null string parses with `str.strptime(format=p, strict=True)` (or ISO-8601 when `pattern=None`) | — |
| `rf.Duration(query=q, start=s, end=e, delta=d, pattern=p)` | Resolves 0, 1, or 2 endpoint source columns (see §6.4), each typed `TemporalFamily` | Each endpoint nullable unless combined with non-null constraint | Optional `pattern` parse check on string endpoints; no sorting enforced by default | — |
| `rf.Text` | `pl.String` | `leaf.nullable` | — (empty string `""` is valid in Relflow) | — |
| `rf.Image` / `rf.Audio` / `rf.Video` | `pl.String` | `leaf.nullable` | `Check.str_length(min_value=1)` (Relflow rejects empty path strings on non-null rows) | — |
| `rf.Vector(n_dim=D)` | `ArrayOrListNumeric(n_dim=D)` (accepts `pl.Array(Numeric, D)` or `pl.List(Numeric)`) | `leaf.nullable` (outer vector) | (1) `list.len() == D` on non-null vectors; (2) zero `null` inner elements (`list.eval(pl.element().is_null()).list.any() == False`) | No `NaN` or `±inf` inner elements |
| `rf.Coordinates` (1-query) | `ArrayOrListNumeric(n_dim=2)` | `leaf.nullable` | Length `== 2`; non-null lat `∈ [-90, 90]`, lon `∈ [-180, 180]` | No `NaN` or `±inf` |
| `rf.Coordinates(query=(lat, lon))` | Two scalar `NumericFamily` columns (`lat`, `lon`) | `leaf.nullable` | `lat`: `Check.in_range(-90.0, 90.0)`; `lon`: `Check.in_range(-180.0, 180.0)` | `is_finite` on both |
| `rf.Index(granularity=g)` | `IndexFamily(granularity=g)` | **`False`** (always required non-null on every record) | — | — |
| `rf.Branch(length=L, overflow=O)` | `ListPanderaSchema(child_schema)` | `True` (or `False` if configured) | If `enforce_branch_overflow` and `L is not None` and `O == Overflow.error`: `Check.list_length(max_value=L)` | — |

Every generated `Column` and `DataFrameSchema` also records its originating Relflow node configuration in `metadata["relflow"]` (and copies `description`), enabling lossless round-tripping (§7).

### 6.4 Query Resolution Graph (`query_resolver.py`)

Because Relflow decouples schema field names from physical source column names via `leaf.queries()`, `from_relflow()` cannot simply iterate `branch.fields` 1-to-1. Instead, `query_resolver.py` performs a two-pass resolution over the `rf.Schema` tree:

1. **Collect source requirements.** Walk every active `Leaf`, `Twig`, and `Branch` in pre-order:
   - Resolve each query string relative to the owning branch address:
     - Plain name (`"amount"`) → column `amount` in the current branch's `DataFrameSchema`.
     - Dotted path (`"meta.price"`) → nested `PanderaSchema` column `meta` with child column `price` in the current branch.
     - Ancestor path (`"../reviewed_at"` or `"/reviewed_at"`) → climbs the branch stack to attach the column requirement on the target ancestor branch's `DataFrameSchema`.
     - Multi-query (`rf.Duration(query=("created_at", "reviewed_at"))`, `rf.Coordinates(query=("lat", "lon"))`) → emits one requirement per queried source path; if a `Duration` specifies both literal `start` and `end` (0 queries), it emits no source column requirement.
     - Unsupported dynamic query steps (`[*]`, `[0]`, `[0:4]`, map `Lookup`) → emit a `UserWarning` and skip column-level validation for that query (or raise `RelflowTranslationError` when `strict_queries=True`).
2. **Merge shared source columns.** When multiple nodes reference the same physical source path (for example, `recorded_at = rf.Index(granularity="hours")` and `dow = rf.Period("day_of_week", query="recorded_at")`):
   - **Requiredness:** `required = any(req.required for req in reqs)`
   - **Nullability:** `nullable = all(req.nullable for req in reqs)` (so `rf.Index`'s `nullable=False` wins over `rf.Period`'s `nullable=True`!)
   - **Dtype:** Intersect the accepted type families (e.g., `IndexFamily(granularity="hours") ∩ TemporalFamily = Date | Datetime`). If the intersection is empty (e.g. one leaf requires `Boolean` and another requires `IntegerFamily` on the same source column), raise `RelflowTranslationError` immediately at schema build time.
   - **Checks:** Concatenate all checks from all referencing nodes (plus any `extra_checks` keyed by either the Relflow node address `"/messages/minutes_since_previous"` or the resolved physical column path).

### 6.5 Prediction Output Schema (`output_schema_from_relflow`)

```python
def output_schema_from_relflow(
    source: rf.Model | type[rf.Model] | rf.Schema | str | Path,
    *,
    retain: Sequence[str] | Mapping[str, Column] | Literal["*"] = (),
    include_embeddings: bool | None = None,
    d_model: int | None = None,
    check_state_simplex: bool = True,
    state_atol: float = 1e-4,
    extra_checks: Mapping[str, Check | Sequence[Check]] | None = None,
) -> pa.DataFrameSchema:
    ...
```

Builds the exact `pandera.polars.DataFrameSchema` matching `model.predict(...)` / `model.write(...)`:

- **`predictions` column** (included whenever `schema.decodes` is non-empty):
  - Nested `PanderaSchema` mirroring the decoded target tree.
  - Each decoded target leaf is a `PanderaSchema` with three fields:
    - `state`: `PanderaSchema` of five non-null `pl.Float32` fields (`valued`, `null`, `padded`, `masked`, `other`), each `Check.in_range(0.0, 1.0)`, plus (when `check_state_simplex=True`) a struct-level check verifying `|sum - 1.0| <= state_atol`.
    - `content`: leaf-specific schema from §2.5 (e.g. `Struct({"probability": Float32 [0, 1]})` for `Boolean`, `Float64` for `Number`, `Array(Float32, n_dim)` for `Vector`, `Array(Float64, 2)` with lat/lon bounds for `Coordinates`, `Struct({"value": String, "probability": Float32, ...})` for `Category`/`Enum` with `Check.isin(enum_labels)` on `Enum`).
    - `inferred`: `pl.Boolean` (`nullable=False`).
  - Targets inside a child `rf.Branch` are wrapped in `ListPanderaSchema(...)`, matching Relflow's record-aligned list of struct predictions.
  - `extra_checks` keyed by Relflow target address (e.g. `{"/hours_to_resolve": [pa.Check.ge(0.0)]}`) attach directly to that target's `content` column (or `content.probability` / `content.value` if nested).
- **`representations` column** (included when `include_embeddings=True` or `include_embeddings is None and bool(schema.embed)`):
  - `ListPanderaSchema` with fields `path: pl.List(pl.String)`, `parents: pl.List(pl.Int64)`, `output_index: pl.Int64`, and `embedding: pl.Array(pl.Float32, d_model)` (validating the exact embedding width `d_model` when known).
- **`inputs` column** (included when `retain` is non-empty):
  - `PanderaSchema` wrapping the retained input columns; if `retain="*"`, inherits the `predict`-stratum input schema columns.

### 6.6 Encoded Batch Validation (`encoded_schema_from_relflow`)

```python
def encoded_schema_from_relflow(
    source: rf.Model | type[rf.Model] | rf.Schema,
    *,
    batch_size: int | None = None,
    strata: Literal["train", "validate", "test", "predict"] | rf.Strata = "train",
) -> pandera.tensordict.TensorDictSchema:
    ...
```

Bridges Relflow's `model.encode(batch, strata=strata)` (which returns an `EncodedInput` holding a `TensorDict` of per-leaf `EncodingBase(TensorClass)` instances) to Pandera's existing `pandera.tensordict.TensorDictSchema`:

- Validates root `batch_size=(batch_size,)` (or `(None,)`).
- For every active leaf at address `/a/b`: validates nested keys `(..., "state")` (`torch.int64`, `Check.in_range(0, 4)`), `(..., "present")` (`torch.bool`), `(..., "trainable")` (`torch.bool`), `(..., "inferred")` (`torch.bool`), and leaf-specific `(..., "content")` dtype and trailing tensor dimensions (e.g. `(..., n_dim)` for `Vector`, `(..., 2)` for `Coordinates`).
- Especially valuable for testing custom `rf.LeafType` `Encoding.new()` implementations and debugging branch padding geometry.

---

## 7. Pandera → Relflow Translation

### 7.1 Metadata Helpers (`pandera/relflow/metadata.py`)

Plain Pandera schemas translate without any Relflow annotations, and teams that want fine-grained control over modeling intent attach namespaced metadata via `rf_field` and `rf_branch`:

```python
def rf_field(
    leaf_type: type[rf.Leaf] | rf.Leaf | type[rf.Twig] | rf.Twig | str | None = None,
    *,
    predict: bool = False,
    hide: Any = (),
    task: Any = None,
    query: str | tuple[str, ...] | None = None,
    embed: bool = False,
    weight: float = 1.0,
    active: bool = True,
    ignore: bool = False,
    **leaf_kwargs: Any,
) -> dict[str, Any]:
    """Return a ``{"relflow": RelflowFieldMeta(...)}`` dict for ``Field(metadata=...)``
    or ``Column(metadata=...)``."""


def rf_branch(
    *,
    length: int | None = None,
    overflow: Literal["tail", "head", "error", "random"] = "tail",
    chronological: bool = False,
    fieldwise: bool | None = None,
    mixer: Any = None,
    causal: bool | None = None,
    reduction: Any = None,
    attention: bool | None = None,
    cross: bool | None = None,
    n_heads: int | None = None,
    ffnx: int | None = None,
    dropout: float | None = None,
    predict: bool = False,
    hide: Any = (),
    ignore_fields: tuple[str, ...] = (),
    ablate: float = 0.0,
    task: Any = None,
    query: str | None = None,
    embed: bool = False,
) -> dict[str, Any]:
    """Return a ``{"relflow": RelflowBranchMeta(...)}`` dict for nested
    ``list[ChildModel]`` fields or ``ListPanderaSchema`` columns."""
```

Key design details:
- `rf_field(ignore=True)` marks application-only columns (e.g. `customer_id`, `event_uuid`) so `to_relflow_*()` excludes them from the Relflow neural graph while surfacing them as recommended `retain` keys.
- `rf_field(...)` also accepts an already-instantiated Relflow leaf/twig (e.g., `rf_field(rf.Period("day_of_week", "hour_of_day"))`, `rf_field(rf.Index(granularity="hours"))`, `rf_field(rf.Duration(query=("created_at", "closed_at"), granularity="hours"))`).
- `RelflowFieldMeta` and `RelflowBranchMeta` are JSON/YAML-serializable dataclasses so `schema.to_yaml()` preserves them cleanly.

### 7.2 Deterministic Inference Rules (Pandera → Relflow)

When a column has no explicit `leaf_type` in `metadata["relflow"]`, `to_relflow_*()` applies the following deterministic mapping:

| Pandera Dtype / Annotation / Check | Inferred Relflow Node | Notes |
|---|---|---|
| `pl.Boolean` / `bool` | `rf.Boolean` | — |
| `pl.Int*`, `pl.UInt*`, `pl.Float*` / `int`, `float` | `rf.Number` | Unless `Check.isin(vals)` + `infer_enum_from_isin=True` → `rf.Enum(*vals)` |
| `pl.Enum(cats)` / `typing.Literal[...]` / plain `enum.Enum` | `rf.Enum(*cats)` | Preserves declaration order from `pandera/_enum_literal.py` |
| Ordered `enum.IntEnum` / `dtypes.Category(ordered=True)` | `rf.Ordinal(values=tuple(cats))` | Leverages Pandera's ordered enum support (#2515) |
| `pl.Categorical` / `dtypes.Category(ordered=False)` | `rf.Category` | Online vocabulary |
| `pl.String` / `str` + `Check.isin(vals)` | `rf.Enum(*vals)` | When `infer_enum_from_isin=True` (default) |
| `pl.String` / `str` + `semantic=SemanticType.UUID` | `rf.Hash` | Avoids unbounded ID vocabulary |
| `pl.String` / `str` (default) | `rf.Category` | Configurable via `default_string_leaf: Literal["category", "text", "hash"] = "category"`. Never silently defaults to `rf.Text` to avoid unintended Hugging Face encoder downloads. |
| `pl.Binary` / `bytes` | `rf.Hash` | — |
| `pl.Date` / `pl.Datetime` | Raises `RelflowTranslationError` unless `rf_field(rf.Period/Duration/Index)` or `default_temporal_parts` is set | Relflow `rf.Period` requires explicit calendar parts and has no default; failing fast avoids guessing wrong seasonality |
| `pl.Array(Numeric, n_dim)` | `rf.Vector(n_dim=n_dim)` | Fixed-width numeric vector |
| `pl.List(Scalar)` | `rf.Set` | Unordered label membership |
| `ListPanderaSchema(child)` / `list[ChildModel]` | `rf.Branch(...)` (or `rf.Branch.chronological(...)` if `chronological=True`) | Recursive translation of `child` |
| `PanderaSchema(child)` (single non-repeated `pl.Struct`) | Sibling leaves in the parent branch with dotted `query=f"{col}.{field}"` (named `f"{col}__{field}"`) | Because `rf.Branch` is always a *repeated* list collection, flattening a singleton struct via dotted `query` preserves exact physical reading without fabricating a length-1 list! |

**Propagated attributes:**
- `column.nullable` → `leaf.nullable`
- `column.description` / `schema.description` → `leaf.description` / `branch.description`
- `targets: Sequence[str] | None` parameter on `to_relflow_*()` lets callers designate `predict=True` targets by path (e.g. `targets=["churn_90d"]` or `targets=["/claims/paid_amount"]`) without mutating a shared ETL `DataFrameSchema`.

### 7.3 Target Constructors

```python
def to_relflow_schema(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel],
    *,
    preset: str | None = None,
    d_model: int | None = None,
    n_heads: int | None = None,
    ffnx: int | None = None,
    targets: Sequence[str] | None = None,
    ignore: Sequence[str] = (),
    default_string_leaf: Literal["category", "text", "hash"] = "category",
    default_temporal_parts: Sequence[str] | None = None,
    infer_enum_from_isin: bool = True,
) -> rf.Schema:
    ...


def to_relflow_model(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel],
    *,
    preset: str | None = "small",
    d_model: int | None = None,
    n_heads: int | None = None,
    batch_size: int = 1,
    targets: Sequence[str] | None = None,
    ignore: Sequence[str] = (),
    **options: Any,
) -> rf.Model:
    ...


def to_relflow_yaml(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel],
    stream: str | Path | IO[str] | None = None,
    *,
    preset: str | None = "small",
    targets: Sequence[str] | None = None,
    ignore: Sequence[str] = (),
    **options: Any,
) -> str | None:
    """Serialize a Pandera schema into a Relflow YAML template loadable via
    ``rf.Model.from_yaml(...)``."""
```

`to_relflow_yaml()` emits Relflow's exact `template.py` YAML structure (`preset`, root options, and nested `fields` mapping with `type: branch | number | category | enum | ...`), validated against Relflow's template rules without requiring GPU or torch model initialization.

---

## 8. Runtime Pipeline, Synthesis & Compatibility Integration

### 8.1 Validation Preprocessor & Postprocessor (`pandera/relflow/pipeline.py`)

Relflow's `@rf.preprocess` injects `(frame, *, strata, schema, encoding_context)` into every preprocessor, and supports returning a single `pl.DataFrame`, an iterable of frames, or `None` to discard an empty/dropped partition.

```python
def validation_preprocessor(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel] | rf.Model | type[rf.Model] | rf.Schema | None = None,
    *,
    scope: Literal["partition", "dataset"] = "partition",
    lazy: bool = False,
    on_error: Literal["raise", "warn", "drop"] = "raise",
    sample: int | None = None,
    validation_depth: ValidationDepth | None = None,
    from_relflow_kwargs: Mapping[str, Any] | None = None,
) -> rf.Preprocessor[pl.DataFrame | None]:
    ...


def validation_postprocessor(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel] | rf.Model | type[rf.Model] | rf.Schema,
    *,
    lazy: bool = False,
    on_error: Literal["raise", "warn", "drop"] = "raise",
    validation_depth: ValidationDepth | None = None,
    output_schema_kwargs: Mapping[str, Any] | None = None,
) -> rf.Postprocessor:
    ...
```

**Runtime capabilities:**

1. **Zero-boilerplate auto-stratum mode (`schema=None`).** When `validation_preprocessor()` is passed to `rf.ArrowDataModule(preprocessor=prf.validation_preprocessor(from_relflow_kwargs={"reject_other_state": True, "extra_checks": ...}))` without an explicit Pandera schema, it uses the `schema` and `strata` arguments that Relflow injects at runtime, compiling and caching one `DataFrameSchema` per `(schema_fingerprint, strata)` pair! That means a single preprocessor validates `train`, `validate`, `test`, and `predict` splits with stratum-accurate target rules automatically.
2. **Multiprocessing & DDP safety.** Internally wraps a top-level picklable callable class `_PanderaValidationPreprocessor` (never a local closure) so `rf.ArrowDataModule(num_workers=4, multiprocessing_context="spawn")` works cleanly across worker processes and distributed ranks.
3. **Partition-scoped streaming.** Defaults to `scope="partition"`, ensuring validation never triggers whole-dataset materialization on multi-terabyte Parquet lakes.
4. **Error policies (`on_error`):**
   - `"raise"` (default): Raises `SchemaError` or `SchemaErrors` (with `lazy=True`), enriched with the Relflow `strata` name in context.
   - `"warn"`: Emits a structured `UserWarning` (and logs failure summary) while letting the frame pass through—useful for shadow-mode rollout.
   - `"drop"`: Re-runs with `drop_invalid_rows=True` to filter invalid root observations; if all rows in the partition are dropped, returns `None` (honoring Relflow's discard contract).
5. **Arrow input convenience.** For direct `model.predict(pa_table)` or `ArrowDataModule` inspection outside preprocessors, `validate_arrow(schema, table_or_batch, ...)` performs zero-copy `pl.from_arrow()` validation and returns the original `pa.Table` / `pa.RecordBatch` unchanged (or filtered if `drop_invalid_rows=True`).

### 8.2 Synthetic Data Bridge (`pandera/relflow/synthesis.py`)

```python
def to_synthetic_datamodule(
    schema: pa.DataFrameSchema | type[pa.DataFrameModel] | rf.Model | type[rf.Model] | rf.Schema,
    *,
    train_rows: int = 256,
    validate_rows: int | None = 64,
    test_rows: int | None = None,
    predict_rows: int | None = None,
    batch_rows: int = 256,
    synthesis_backend: str | None = None,
    seed: int = 0,
    from_relflow_kwargs: Mapping[str, Any] | None = None,
    **datamodule_kwargs: Any,
) -> rf.SyntheticDataModule:
    ...
```

- Uses Pandera's `DataFrameSchema.strategy(size=..., synthesis_backend=..., seed=...)` (supporting both Hypothesis and the pluggable Faker/`SemanticType` backend from `specs/pluggable-data-synthesis.md`) to construct restartable zero-argument record generators for each split.
- Derives and passes an explicit `arrow_schema: pyarrow.Schema` to `rf.SyntheticDataModule` (ensuring empty or all-null synthetic batches retain exact Arrow types).
- Automatically generates `train`/`validate`/`test` splits with target columns populated and `predict` split with target columns omitted.
- **Prerequisite:** Phase 1 extends `pandera/strategies/polars_strategies.py` to generate nested `PanderaSchema` (`pl.Struct`) and `ListPanderaSchema` (`pl.List(pl.Struct)`) columns (bounded by branch `length` when present in `metadata["relflow"]` or `Check.list_length`).

### 8.3 Static Schema Compatibility Checking (`pandera/relflow/compat.py`)

```python
@dataclass(frozen=True)
class CompatibilityIssue:
    severity: Literal["error", "warning"]
    code: str  # e.g. "MISSING_COLUMN", "DTYPE_INCOMPATIBLE", "NULLABLE_MISMATCH",
               #      "ENUM_SUBSET_MISMATCH", "VECTOR_DIM_MISMATCH",
               #      "BRANCH_OVERFLOW_RISK", "UNEXPECTED_TARGET_IN_PREDICT"
    address: str
    message: str


@dataclass(frozen=True)
class CompatibilityReport:
    compatible: bool  # True iff zero "error"-severity issues
    strata: str
    issues: tuple[CompatibilityIssue, ...]

    def raise_for_errors(self) -> None: ...


def check_compatibility(
    pandera_schema: pa.DataFrameSchema | type[pa.DataFrameModel],
    relflow_target: rf.Model | type[rf.Model] | rf.Schema | str | Path,
    *,
    strata: Literal["train", "validate", "test", "predict"] | rf.Strata = "train",
    forbid_targets: bool = False,
) -> CompatibilityReport:
    ...
```

Allows CI pipelines and orchestrators (e.g. Flyte/Union workflows) to verify statically—without touching data or loading model weights—that an upstream ETL Pandera schema satisfies a deployed `.rf` model's input contract (or that a model's output matches a downstream consumer's Pandera schema).

---

## 9. Extensibility: Custom Relflow Leaf Types

Relflow users define domain-specific leaf types via `rf.LeafType(...)` or `rf.LeafType.inherit(parent, name=...)` (for example, `acme_bearing` in Relflow's Custom Leaf Types guide).

`pandera.relflow.registry` provides a matching translator protocol and decorator:

```python
class LeafTranslator(Protocol):
    def to_pandera_input(
        self,
        leaf: rf.Leaf,
        ctx: TranslationContext,
    ) -> Mapping[str, Column]: ...

    def to_pandera_output(
        self,
        leaf: rf.Leaf,
        ctx: TranslationContext,
    ) -> Column | None: ...

    def to_relflow(
        self,
        column: Column,
        meta: RelflowFieldMeta,
        ctx: TranslationContext,
    ) -> rf.Leaf: ...


@prf.register_leaf_translator("acme_bearing")
class BearingTranslator:
    def to_pandera_input(self, leaf, ctx):
        col_name = leaf.queries()[0]
        return {
            col_name: pa.Column(
                prf.NumericFamily,
                nullable=leaf.nullable,
                checks=[pa.Check.ge(0.0), pa.Check.lt(360.0)],
            )
        }

    def to_pandera_output(self, leaf, ctx):
        return None  # input-only leaf type

    def to_relflow(self, column, meta, ctx):
        return Bearing(nullable=column.nullable, **meta.leaf_kwargs)
```

**Fallback behavior for unregistered custom leaf types:**
1. If the custom `LeafType` was created via `rf.LeafType.inherit(parent, ...)` and no translator is registered for the child name, `registry` walks `leaf_type.parent_request` up the inheritance chain to inherit the parent translator automatically.
2. If it is a brand-new `rf.LeafType` with no registered translator, `from_relflow()` inspects `leaf_type.types`, `leaf_type.lists`, and `leaf_type.queries` dynamically to synthesize a generic family-dtype `Column` (emitting an informational warning once per leaf type) rather than crashing!

---

## 10. Error Reporting, Serialization & Typing

### 10.1 Error Hierarchy

- `RelflowTranslationError(SchemaDefinitionError)` — raised when a Pandera schema cannot be unambiguously translated to Relflow (e.g., `pl.Datetime` without `Period`/`Duration`/`Index`, conflicting query types on a shared source column, invalid `rf_field` metadata).
- `RelflowCompatibilityError(SchemaError)` — raised by `CompatibilityReport.raise_for_errors()`.
- **Nested validation errors:** When `ListPanderaSchema` fails inside a branch, `SchemaErrors` reports the parent row index and formats the nested path (`messages[3].minutes_since_previous`) so users can trace failures across arbitrarily deep relational trees.

### 10.2 Serialization & Round-Trip Guarantees

| Artifact | Preserved on Round-Trip | Known Lossy Boundaries |
|---|---|---|
| Pandera YAML (`schema.to_yaml()` ↔ `from_yaml()`) | Columns, checks, `ListPanderaSchema`, and `metadata["relflow"]` (`RelflowFieldMeta` / `RelflowBranchMeta`) | Custom Python callable checks (standard Pandera YAML limitation) |
| Relflow YAML (`to_relflow_yaml()` ↔ `from_relflow("model.yaml")`) | Tree structure, leaf types, `nullable`, `Enum`/`Ordinal` values, `Vector.n_dim`, `Branch.length`/`overflow`, `Index.granularity`, `query` paths, `description` | Domain-specific Pandera `Check`s (e.g. `Check.ge(0)`, regex checks) and `Hypothesis` checks are not part of Relflow's YAML schema; retain them in a Pandera schema or pass via `extra_checks` |

### 10.3 Static Type Checking (`mypy` / `pyright`)

- `pandera/relflow/py.typed` inherits package-level PEP 561 typing.
- All public functions carry strict type annotations using `TYPE_CHECKING` guards for optional `relflow` and `torch` imports so static type checkers work whether or not `relflow` is installed.
- `list[ChildModel]` annotations on `pandera.polars.DataFrameModel` are valid standard Python generics under both `mypy` and `pyright`, requiring no custom plugin hacks for basic model definitions.

---

## 11. Packaging, Dependencies & Backward Compatibility

### 11.1 `pyproject.toml` Additions

```toml
[project.optional-dependencies]
relflow = [
    "relflow >= 0.1.0",
    "polars >= 1.20.0",
    "pyarrow >= 13",
]
```

> Note: `relflow` pulls in PyTorch / Lightning, so `relflow` should be evaluated carefully before adding to `all` (mirroring `decisions`, which is kept out of `all` in `pyproject.toml` to keep default dev installs lean; see §13).

### 11.2 Backward Compatibility Matrix

| Surface | Impact | Notes |
|---|---|---|
| Existing `pandera.polars` flat & single-`Struct` (`foo: Foo`) models | **Unchanged** | All existing tests in `tests/polars/test_polars_nested_model.py` continue to pass unchanged. |
| `list[DataFrameModel]` annotation in `pandera.polars` | **Additive** | Previously raised `SchemaInitError`; now supported via `ListPanderaSchema`. Any existing test asserting `SchemaInitError` for `list[DataFrameModel]` will be updated with a `## Backward compatibility` PR note per `AGENTS.md`. |
| Core `pandera` / `pandera.pandas` / `pandera.polars` imports | **Unchanged** | Zero new runtime dependencies; `pandera.relflow` is lazy and opt-in. |
| `Column`, `Field`, `DataFrameSchema` constructors | **Unchanged** | Uses existing `metadata: dict | None` parameter. |

---

## 12. Phased Implementation Plan & Testing Strategy

### Phase 1 — Core Prerequisite: Nested `List[PanderaSchema]` in `pandera.polars`

1. Implement `ListPanderaSchema` in `pandera/engines/polars_engine.py` and wire `pe.List(pe.PanderaSchema(...))` and `Engine.dtype(list[ChildModel])`.
2. Lift the `list[DataFrameModel]` guard in `pandera/api/polars/model.py`.
3. Add `Check.list_length(min_value=..., max_value=...)` in `pandera/api/checks.py` and `pandera/backends/polars/builtin_checks.py`.
4. Add recursive `PanderaSchema` and `ListPanderaSchema` support to `pandera/io/polars_io.py` and `pandera/strategies/polars_strategies.py`.
5. Unit tests in `tests/polars/test_polars_nested_model.py` covering:
   - Single-level and multi-level `list[ChildModel]` (`Customer -> Order -> LineItem`).
   - Null list vs. empty list (`[]`) vs. null element inside list.
   - Zero-row parent frames and all-empty-list frames.
   - Parent-row error attribution with `lazy=True` and `drop_invalid_rows=True`.
   - Inner coercion round-trip preserving parent row order and null/empty lists.
   - YAML serialization and `.example()` synthesis.

### Phase 2 — Core Interop (`pandera.relflow` Bidirectional Translation & Compatibility)

1. Implement `pandera/relflow/{_typing,dtypes,metadata,registry,query_resolver}.py`.
2. Implement all 17 built-in leaf translators + `rf.Index` in `builtin_translators.py`.
3. Implement `from_relflow()`, `output_schema_from_relflow()`, `to_relflow_schema()`, `to_relflow_model()`, `to_relflow_yaml()`, and `check_compatibility()`.
4. Test suite in `tests/relflow/`:
   - Parametrized translation matrix across all 17 built-in leaf types + `rf.Index` × 4 strata (`train`, `validate`, `test`, `predict`).
   - Query resolution tests: renamed `query`, dotted nested struct `query`, multi-column `Duration`/`Coordinates`, `../` and `/...` ancestor references, shared source columns (`Index` + `Period`), conflicting type errors.
   - `State.other` (`NaN` / `±inf`), `±2^53` integer bounds, `Enum` case/strip folding, `Ordinal` rank vs. declared values, `Vector` wrong width / null elements, `Branch` `overflow="error"`.
   - Prediction output schema verified against real `model.predict()` outputs across root targets, branch targets, `embed=True` (`representations`), and `retain=(...)` (`inputs`).
   - Round-trip tests: `rf.Model` → `from_relflow` → `to_relflow_schema` / `to_relflow_yaml` → `rf.Model.from_yaml`.
   - Static `check_compatibility()` tests for every issue code.

### Phase 3 — Runtime Pipeline, Synthesis, TensorDict & Broader Backends

1. Implement `validation_preprocessor()`, `validation_postprocessor()`, and `validate_arrow()` in `pipeline.py`.
2. Implement `to_synthetic_datamodule()` in `synthesis.py`.
3. Implement `encoded_schema_from_relflow()` (`pandera.tensordict`) in `from_relflow.py`.
4. Add `pandera.pyarrow` and `pandera.dataframe` (generic narwhals) backend targets once `specs/generic-dataframe.md` closes nested `List[Struct]` validation in the narwhals backend.
5. Integration tests in `tests/relflow/test_relflow_pipeline.py`:
   - End-to-end `rf.ArrowDataModule` + `validation_preprocessor` with `num_workers=0` and `num_workers=2` (`spawn` picklability verification).
   - Auto-stratum validation switching automatically between `train` and `predict`.
   - `on_error="drop"` returning `None` on all-invalid partitions.
   - `rf.Writer(..., postprocessor=validation_postprocessor(...))` for both Parquet and Arrow IPC formats.
   - End-to-end 1-epoch `model.fit(to_synthetic_datamodule(...))` smoke test.
   - `encoded_schema_from_relflow(model).validate(model.encode(df))`.
6. Add `extra='relflow'` session in `noxfile.py` and user guide under `docs/source/relflow_guide/`.

---

## 13. Open Design Questions

1. **Module placement & packaging:** Should the integration ship inside `pandera` as `pandera.relflow` with optional extra `pandera[relflow]` (matching `pandera.decisions` and `pandera.tensordict`), or as a separate plugin package `pandera-relflow`?
   - *Recommendation:* Ship as `pandera.relflow` (`pandera[relflow]`, excluded from `all` like `decisions` so PyTorch/Lightning stay opt-in) to keep Phase 1 (`ListPanderaSchema`) and Phase 2 tightly co-evolved, while keeping `register_leaf_translator` open for external packages.
2. **Flexible type-family dtypes vs. strict physical dtypes in `from_relflow()`:** Should `rf.Number` default to `NumericFamily` (matching Relflow's Arrow contract without forcing casts) or `pl.Float64`?
   - *Recommendation:* Default to `NumericFamily` (and `LabelFamily`, `HashableFamily`, `TemporalFamily`) so valid Relflow tables with `Int32`/`Float32` columns pass zero-copy; coerce to canonical Polars dtypes when `coerce=True`.
3. **Default policy for `State.other` (`NaN` / `±inf`):** Should `reject_other_state` default to `False` (faithful to Relflow's runtime contract, where `NaN` is a first-class state) or `True` (matching Pandera's strict data-quality defaults)?
   - *Recommendation:* Default `reject_other_state=False` so `from_relflow(MyModel)` accurately reflects what Relflow accepts, and prominently document `reject_other_state=True` for strict ETL validation gates.
4. **Default string leaf in `to_relflow_*()`:** Should bare `str` columns without `rf_field(...)` default to `rf.Category` or raise `RelflowTranslationError` requiring an explicit choice between `Category`, `Text`, and `Hash`?
   - *Recommendation:* Default to `rf.Category` with an explicit `default_string_leaf` knob (and never silently default to `rf.Text`, which triggers Hugging Face encoder downloads).
5. **Singleton `Struct` translation in `to_relflow_*()`:** When a Pandera schema contains a non-repeated nested struct (`address: AddressModel`), flattening its children via dotted `query="address.city"` avoids creating a fake length-1 `rf.Branch`. Should we also allow opting into a length-1 `rf.Branch` if users want struct-level field attention?
   - *Recommendation:* Default to dotted `query` flattening (faithful to Arrow physical layout) and allow overriding via `rf_branch(...)` if the caller wraps it in a list in a preprocessor.
