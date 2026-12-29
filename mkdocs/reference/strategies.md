[API reference](./index.html) › **Data Synthesis Strategies**

---

# Data Synthesis Strategies

Modules implementing `strategy()` / `example()` for each backend, plus the
pluggable synthesis layer that produces realistic values. See the
[user guide](../data_synthesis_strategies.html) for how to use these.

## Backend strategies

| API | Description |
| --- | --- |
| [`pandas_strategies`](./generated/pandera.strategies.pandas_strategies.html) | Data synthesis for the pandas backend, and the module-level entry points (`dataframe_strategy`, `series_strategy`, `column_strategy`, ...) the other backends build on. |
| [`faker_strategies`](./generated/pandera.strategies.faker_strategies.html) | The built-in `"faker"` backend, mapping semantic dtypes such as `Name` or `ZipCode` to [Faker](https://faker.readthedocs.io/) providers. Opt in with `pandera[strategy-faker]`. |

## Constraints

The merged, dtype-agnostic constraint value that [constraint
adapters](../data_synthesis_strategies.html#custom-constraints) return and the
synthesis layer intersects before lowering to a single generator.

| API | Description |
| --- | --- |
| [`FieldConstraints`](./generated/pandera.strategies.constraints.FieldConstraints.html) | Aggregated numeric, membership, regex and length constraints for one field, with `merge` semantics. |
| [`ConstraintConflictError`](./generated/pandera.strategies.constraints.ConstraintConflictError.html) | Raised when two constraint sets are jointly unsatisfiable. |

## Pluggable synthesis backends

The structural protocols and registry behind the opt-in [realistic synthesis
backends](../data_synthesis_strategies.html#synthesis-backends). Backends are
duck-typed, so you never inherit from these.

| API | Description |
| --- | --- |
| [`SynthesisBackend`](./generated/pandera.api.synthesis.protocol.SynthesisBackend.html) | Protocol for a named, registered backend. |
| [`FieldGenerator`](./generated/pandera.api.synthesis.protocol.FieldGenerator.html) | Protocol for a field-level realistic value generator. |
| [`SemanticType`](./generated/pandera.api.synthesis.semantic.SemanticType.html) | The semantic categories backends receive from semantic dtypes. |
| [`register_synthesis_backend`](./generated/pandera.api.synthesis.registry.register_synthesis_backend.html) | Register a backend under a name. |
| [`get_synthesis_backend`](./generated/pandera.api.synthesis.registry.get_synthesis_backend.html) | Resolve a backend by name, falling back to installed entry points. |

Related: [`SynthesisBackendNotFoundError`](./generated/pandera.errors.SynthesisBackendNotFoundError.html)
in the [errors](./errors.html) section.
