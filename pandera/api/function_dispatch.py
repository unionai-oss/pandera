"""Multidispatcher implementation."""

import types
from collections.abc import Callable
from inspect import signature
from typing import Union, get_args, get_origin


class Dispatcher:
    """Dispatch implementation."""

    def __init__(self):
        self._function_registry: dict[type, Callable] = {}
        self._name = None

    def register(self, fn):
        # Get function signature
        self._name = fn.__name__
        data_types = get_first_arg_type(fn)
        for data_type in data_types:
            self._function_registry[data_type] = fn

    def __call__(self, *args, **kwargs):
        # Walk the MRO so that subclasses of a registered type are supported,
        # e.g. a geopandas.GeoDataFrame uses the pandas.DataFrame function.
        input_data_type = type(args[0])
        for data_type in input_data_type.__mro__:
            if data_type in self._function_registry:
                return self._function_registry[data_type](*args, **kwargs)
        raise KeyError(input_data_type)

    @property
    def co_code(self):
        """Method for getting bytecode of all the registered functions."""
        _code = b""
        for fn in self._function_registry.values():
            _code += fn.__code__.co_code
        return _code

    @property
    def __name__(self):
        return f"{self._name}"

    def __str__(self):
        return f"{self._name}"

    def __repr__(self):
        return f"{self._name}"


def get_first_arg_type(fn):
    fn_sig = signature(fn)

    # register the check strategy for this particular check, identified
    # by the check `name`, and the data type of the check function. This
    # supports Union types. Also assume that the data type of the data
    # object to validate is the first argument.
    data_type = [*fn_sig.parameters.values()][0].annotation

    if get_origin(data_type) in (tuple, tuple):
        data_type, *_ = get_args(data_type)

    origin = get_origin(data_type)
    if origin is Union or origin is types.UnionType:
        data_types = get_args(data_type)
    else:
        data_types = (data_type,)

    return data_types
