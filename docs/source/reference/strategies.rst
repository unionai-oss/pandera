.. _api-strategies:

Data Synthesis Strategies
=========================

.. autosummary::
   :toctree: generated
   :template: strategies_module.rst
   :nosignatures:

   pandera.strategies.pandas_strategies

.. autosummary::
   :toctree: generated
   :template: module.rst
   :nosignatures:

   pandera.strategies.faker_strategies

Constraints
-----------

``FieldConstraints`` is the merged, dtype-agnostic constraint value that
:ref}`constraint adapters <custom-constraints>` return and the synthesis layer
intersects before lowering to a single generator.

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   pandera.strategies.constraints.FieldConstraints
   pandera.strategies.constraints.ConstraintConflictError

Pluggable Synthesis Backends
----------------------------

The structural protocols and registry behind the opt-in
:ref}`realistic synthesis backends <synthesis-backends>`. The two protocols are
rendered as classes because they are ``typing.Protocol`` subclasses; the
registry helpers are functions.

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   pandera.api.synthesis.protocol.SynthesisBackend
   pandera.api.synthesis.protocol.FieldGenerator
   pandera.api.synthesis.semantic.SemanticType

.. autosummary::
   :toctree: generated
   :nosignatures:

   pandera.api.synthesis.registry.register_synthesis_backend
   pandera.api.synthesis.registry.get_synthesis_backend

See also :class:`~pandera.errors.SynthesisBackendNotFoundError` in the
:ref:`error hierarchy <api-errors>`.
