"""Register semantic string data types with a dtype engine.

Each built-in semantic type in :mod:`pandera.dtypes` (``Name``, ``ZipCode``,
...) is an abstract :class:`~pandera.dtypes.String`. An engine makes it
concrete by subclassing its own string data type, so a semantic column
validates and coerces exactly like a plain string column of that engine,
while its dtype still carries the semantic category for data synthesis.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from pandera import dtypes


def _base_string_instance(self: Any, base_cls: type) -> Any:
    """Return the engine's plain string dtype with the same parameters."""
    if dataclasses.is_dataclass(base_cls):
        params = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(base_cls)
            if field.init
        }
        try:
            return base_cls(**params)
        except TypeError:
            pass
    return base_cls()


def register_semantic_dtypes(
    engine: Any,
    string_dtype_cls: type,
    module: str,
) -> dict[str, type]:
    """Register one concrete dtype per built-in semantic string type.

    :param engine: the engine class, e.g. ``pandas_engine.Engine``.
    :param string_dtype_cls: the engine's string data type that the semantic
        types build on.
    :param module: module name the new classes report as their own.
    :returns: a mapping of class name to the registered data type class, to
        be added to the engine module's namespace.
    """
    registered: dict[str, type] = {}
    for abstract_cls in dtypes.SEMANTIC_STRING_DTYPES:

        def check(
            self,
            pandera_dtype,
            data_container=None,
            _base=string_dtype_cls,
        ):
            # Validate like a plain string: the semantic category only
            # matters for synthesis, never for validation.
            base = _base_string_instance(self, _base)
            if isinstance(pandera_dtype, dtypes.SemanticString):
                pandera_dtype = _base_string_instance(
                    pandera_dtype, type(base)
                )
            return base.check(pandera_dtype, data_container)

        name = abstract_cls.__name__
        semantic_cls = type(
            name,
            (string_dtype_cls, abstract_cls),
            {
                "__module__": module,
                "__qualname__": name,
                "__doc__": (
                    f"{abstract_cls.__doc__} Validated as "
                    f":class:`{string_dtype_cls.__name__}`."
                ),
                "check": check,
            },
        )
        semantic_cls = dtypes.immutable(
            semantic_cls,
            init=dataclasses.is_dataclass(string_dtype_cls)
            and any(f.init for f in dataclasses.fields(string_dtype_cls)),
        )
        engine.register_dtype(
            semantic_cls,
            equivalents=[abstract_cls, abstract_cls()],
        )
        registered[name] = semantic_cls
    return registered
