"""Data validation check definition."""

import operator as op
import re
from collections.abc import Callable, Hashable, Iterable
from typing import (
    Any,
    Optional,
    TypeVar,
    Union,
)

from pandera import errors
from pandera.api.base.checks import BaseCheck, CheckResult

T = TypeVar("T")

COLUMN_COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "equal_to": op.eq,
    "not_equal_to": op.ne,
    "greater_than": op.gt,
    "greater_than_or_equal_to": op.ge,
    "less_than": op.lt,
    "less_than_or_equal_to": op.le,
}
"""Operators supported by :meth:`Check.compare_columns`."""


class Check(BaseCheck):
    """Check a data object for certain properties."""

    def __init__(
        self,
        check_fn: Callable,
        groups: Union[str, list[Hashable]] | None = None,
        groupby: Union[str, list[str], Callable] | None = None,
        ignore_na: bool = True,
        element_wise: bool = False,
        native: bool = True,
        name: str | None = None,
        error: str | None = None,
        raise_warning: bool = False,
        n_failure_cases: int | None = None,
        title: str | None = None,
        description: str | None = None,
        statistics: dict[str, Any] | None = None,
        strategy: Any | None = None,
        constraint: Any | None = None,
        determined_by_unique: bool = False,
        **check_kwargs,
    ) -> None:
        """Apply a validation function to a data object.

        :param check_fn: A function to check data object. For Column
            or SeriesSchema checks, if element_wise is False, this function
            should have the signature: ``Callable[[pd.Series],
            Union[pd.Series, bool]]``, where the output series is a boolean
            vector.

            If element_wise is True, this function should have the signature:
            ``Callable[[Any], bool]``, where ``Any`` is an element in the
            column.

            For DataFrameSchema checks, if element_wise=False, fn
            should have the signature: ``Callable[[pd.DataFrame],
            Union[pd.DataFrame, pd.Series, bool]]``, where the output dataframe
            or series contains booleans.

            If element_wise is True, fn is applied to each row in
            the dataframe with the signature ``Callable[[pd.Series], bool]``
            where the series input is a row in the dataframe.
        :param groups: The dict input to the `fn` callable will be constrained
            to the groups specified by `groups`.
        :param groupby: If a string or list of strings is provided, these
            columns are used to group the Column series. If a
            callable is passed, the expected signature is: ``Callable[
            [pd.DataFrame], pd.core.groupby.DataFrameGroupBy]``

            In the case of ``Column`` checks, this function has access to the
            entire dataframe, but ``Column.name`` is selected from this
            DataFrameGroupby object so that a SeriesGroupBy object is passed
            into ``check_fn``.

            Specifying the groupby argument changes the ``check_fn`` signature
            to:

            ``Callable[[Dict[Union[str, Tuple[str]], pd.Series]], Union[bool, pd.Series]]``  # noqa

            where the input is a dictionary mapping
            keys to subsets of the column/dataframe.
        :param ignore_na: If True, null values will be ignored when determining
            if a check passed or failed. For dataframes, ignores rows with any
            null value. *New in version 0.4.0*
        :param element_wise: Whether or not to apply validator in an
            element-wise fashion. If bool, assumes that all checks should be
            applied to the column element-wise. If list, should be the same
            number of elements as checks.
        :param native: If True (default), the check function receives the raw
            native frame and the column key as positional args:
            ``check_fn(native_frame, key)``. If False, the check function
            receives a Narwhals expression ``nw.col(key)`` (a ``nw.Expr``)
            as its sole argument: ``check_fn(nw.col(key))``. Builtin checks
            use ``native=False``. Note: This parameter only applies when
            using the Narwhals backend; it is ignored by the native pandas,
            polars, and ibis backends.
        :param name: optional name for the check.
        :param error: custom error message if series fails validation
            check.
        :param raise_warning: if True, raise a SchemaWarning and do not throw
            exception instead of raising a SchemaError for a specific check.
            This option should be used carefully in cases where a failing
            check is informational and shouldn't stop execution of the program.
        :param n_failure_cases: report the first n unique failure cases. If
            None, report all failure cases.
        :param title: A human-readable label for the check.
        :param description: An arbitrary textual description of the check.
        :param statistics: kwargs to pass into the check function. These values
            are serialized and represent the constraints of the checks.
        :param strategy: A hypothesis strategy, used for implementing data
            synthesis strategies for this check. See the
            :ref:`User Guide <custom-strategies>` for more details.
        :param constraint: An optional constraint adapter that returns a
            ``FieldConstraints`` value describing the bounds/membership/regex
            constraints this check encodes. When present, the strategy
            builder aggregates this with sibling constraints and emits a
            single hypothesis strategy in one shot, avoiding ``.filter``
            chaining. See :ref:`User Guide <custom-strategies>` for more
            details.
        :param determined_by_unique: If True, indicates that this check's
            result is fully determined by the unique values in the data, meaning
            duplicate values don't affect the outcome. This enables significant
            performance optimizations for MultiIndex validation when dealing with
            large datasets. If True, the check function must produce the same result
            whether applied to unique values or full values.
        :param check_kwargs: key-word arguments to pass into ``check_fn``

        :example:

        The example below uses ``pandas``, but will apply to any of the supported
        :ref:`dataframe libraries <dataframe-libraries>`.

        >>> import pandas as pd
        >>> import pandera.pandas as pa
        >>>
        >>>
        >>> # column checks are vectorized by default
        >>> check_positive = pa.Check(lambda s: s > 0)
        >>>
        >>> # define an element-wise check
        >>> check_even = pa.Check(lambda x: x % 2 == 0, element_wise=True)
        >>>
        >>> # checks can be given human-readable metadata
        >>> check_with_metadata = pa.Check(
        ...     lambda x: True,
        ...     title="Always passes",
        ...     description="This check always passes."
        ... )
        >>>
        >>> # specify assertions across categorical variables using `groupby`,
        >>> # for example, make sure the mean measure for group "A" is always
        >>> # larger than the mean measure for group "B"
        >>> check_by_group = pa.Check(
        ...     lambda measures: measures["A"].mean() > measures["B"].mean(),
        ...     groupby=["group"],
        ... )
        >>>
        >>> # define a wide DataFrame-level check
        >>> check_dataframe = pa.Check(
        ...     lambda df: df["measure_1"] > df["measure_2"])
        >>>
        >>> measure_checks = [check_positive, check_even, check_by_group]
        >>>
        >>> schema = pa.DataFrameSchema(
        ...     columns={
        ...         "measure_1": pa.Column(int, checks=measure_checks),
        ...         "measure_2": pa.Column(int, checks=measure_checks),
        ...         "group": pa.Column(str),
        ...     },
        ...     checks=check_dataframe
        ... )
        >>>
        >>> df = pd.DataFrame({
        ...     "measure_1": [10, 12, 14, 16],
        ...     "measure_2": [2, 4, 6, 8],
        ...     "group": ["B", "B", "A", "A"]
        ... })
        >>>
        >>> schema.validate(df)[["measure_1", "measure_2", "group"]]
            measure_1  measure_2 group
        0         10          2     B
        1         12          4     B
        2         14          6     A
        3         16          8     A

        See :ref:`here<checks>` for more usage details.

        """
        super().__init__(name=name, error=error)
        if element_wise and groupby is not None:
            raise errors.SchemaInitError(
                "Cannot use groupby when element_wise=True."
            )
        self._check_fn = check_fn
        self._check_kwargs = check_kwargs
        self.element_wise = element_wise
        self.native = native
        self.name = name or getattr(
            self._check_fn, "__name__", self._check_fn.__class__.__name__
        )
        self.ignore_na = ignore_na
        self.raise_warning = raise_warning
        self.n_failure_cases = n_failure_cases
        self.title = title
        self.description = description
        self.determined_by_unique = determined_by_unique

        if groupby is None and groups is not None:
            raise ValueError(
                "`groupby` argument needs to be provided when `groups` "
                "argument is defined"
            )

        if isinstance(groupby, str):
            groupby = [groupby]
        self.groupby = groupby
        if isinstance(groups, str):
            groups = [groups]
        self.groups: list[Hashable] | None = groups

        self.statistics = statistics or check_kwargs or {}
        self.statistics_args = [*self.statistics.keys()]
        self.strategy = strategy
        self.constraint = constraint

    @property
    def registry_name(self) -> str | None:
        """Name this check can be looked up under in the ``Check`` registry.

        ``name`` may have been replaced by a user-supplied ``name=``, which hides
        the check from every registry lookup. The check function keeps the
        dispatcher name, so fall back to it -- the same rule
        :meth:`Check.__call__` applies for the backend reload (see #2042).
        """
        if self in Check:
            return self.name
        check_fn_name = getattr(self._check_fn, "__name__", None)
        if check_fn_name is not None and hasattr(Check, check_fn_name):
            return check_fn_name
        return None

    def __call__(
        self,
        check_obj: Any,
        column: str | None = None,
    ) -> CheckResult:
        """Validate DataFrame or Series.

        :param check_obj: DataFrame of Series to validate.
        :param column: for dataframe checks, apply the check function to this
            column.
        :returns: CheckResult tuple containing:

            ``check_output``: boolean scalar, ``Series`` or ``DataFrame``
            indicating which elements passed the check.

            ``check_passed``: boolean scalar that indicating whether the check
            passed overall.

            ``checked_object``: the checked object itself. Depending on the
            options provided to the ``Check``, this will be a Series,
            DataFrame, or if the ``groupby`` option is supported by the validation
            backend and specified, a ``Dict[str, Series]`` or ``Dict[str, DataFrame]``
            where the keys are distinct groups.

            ``failure_cases``: subset of the check_object that failed.
        """
        # Reload the function here in case additional type signatures have been registered
        # for a specific built-in check. Use the check function's own name (the dispatcher
        # name) rather than ``self.name``, since the latter may have been overridden by a
        # user-supplied ``name=`` and would otherwise skip this reload (see #2042).
        builtin_check_name = getattr(self._check_fn, "__name__", None)
        if builtin_check_name is not None and self.is_builtin_check(
            builtin_check_name
        ):
            self._check_fn = self.get_builtin_check_fn(builtin_check_name)
        backend = self.get_backend(check_obj)(self)
        return backend(check_obj, column)

    @classmethod
    def equal_to(cls, value: Any, **kwargs) -> "Check":
        """Ensure all elements of a data container equal a certain value.

        :param value: values in this data object must be
            equal to this value.
        """
        return cls.from_builtin_check_name(
            "equal_to",
            kwargs,
            error=f"equal_to({value})",
            defaults={"determined_by_unique": True},
            value=value,
        )

    @classmethod
    def not_equal_to(cls, value: Any, **kwargs) -> "Check":
        """Ensure no elements of a data container equals a certain value.

        :param value: This value must not occur in the data object.
        """
        return cls.from_builtin_check_name(
            "not_equal_to",
            kwargs,
            error=f"not_equal_to({value})",
            defaults={"determined_by_unique": True},
            value=value,
        )

    @classmethod
    def greater_than(cls, min_value: Any, **kwargs) -> "Check":
        """
        Ensure values of a data container are strictly greater than a minimum
        value.

        :param min_value: Lower bound to be exceeded. Must be a type comparable
            to the dtype of the data object to be validated (e.g. a
            numerical type for float or int and a datetime for datetime).
        """
        if min_value is None:
            raise ValueError("min_value must not be None")
        return cls.from_builtin_check_name(
            "greater_than",
            kwargs,
            error=f"greater_than({min_value})",
            defaults={"determined_by_unique": True},
            min_value=min_value,
        )

    @classmethod
    def greater_than_or_equal_to(cls, min_value: Any, **kwargs) -> "Check":
        """Ensure all values are greater or equal a certain value.

        :param min_value: Allowed minimum value for values of the data. Must be
            a type comparable to the dtype of the data object to be
            validated.
        """
        if min_value is None:
            raise ValueError("min_value must not be None")
        return cls.from_builtin_check_name(
            "greater_than_or_equal_to",
            kwargs,
            error=f"greater_than_or_equal_to({min_value})",
            defaults={"determined_by_unique": True},
            min_value=min_value,
        )

    @classmethod
    def less_than(cls, max_value: Any, **kwargs) -> "Check":
        """Ensure values of a series are strictly below a maximum value.

        :param max_value: All elements of a series must be strictly smaller
            than this. Must be a type comparable to the dtype of the
            data object to be validated.
        """
        if max_value is None:
            raise ValueError("max_value must not be None")
        return cls.from_builtin_check_name(
            "less_than",
            kwargs,
            error=f"less_than({max_value})",
            defaults={"determined_by_unique": True},
            max_value=max_value,
        )

    @classmethod
    def less_than_or_equal_to(cls, max_value: Any, **kwargs) -> "Check":
        """Ensure values of a series are strictly below a maximum value.

        :param max_value: Upper bound not to be exceeded. Must be a type
            comparable to the dtype of the data object to be
            validated.
        """
        if max_value is None:
            raise ValueError("max_value must not be None")
        return cls.from_builtin_check_name(
            "less_than_or_equal_to",
            kwargs,
            error=f"less_than_or_equal_to({max_value})",
            defaults={"determined_by_unique": True},
            max_value=max_value,
        )

    @classmethod
    def in_range(
        cls,
        *args,
        min_value: T | None = None,
        max_value: T | None = None,
        include_min: bool = True,
        include_max: bool = True,
        **kwargs,
    ) -> "Check":
        """Ensure all values of a series are within an interval.

        Both endpoints must be a type comparable to the dtype of the
        data object to be validated.

        :param args: Positional arguments. If a single value is provided, it
            represents the exact value. If two values are provided, they
            represent min_value and max_value respectively. If three values
            are provided, they represent min_value, max_value, and include_min
            respectively. If four values are provided, they represent min_value,
            max_value, include_min, and include_max respectively.
        :param min_value: Left / lower endpoint of the interval.
        :param max_value: Right / upper endpoint of the interval. Must not be
            smaller than min_value.
        :param include_min: Defines whether min_value is also an allowed value
            (the default) or whether all values must be strictly greater than
            min_value.
        :param include_max: Defines whether min_value is also an allowed value
            (the default) or whether all values must be strictly smaller than
            max_value.

        :example:

        >>> import pandera as pa
        >>>
        >>> positional_check = pa.Check.in_range(0, 1)
        >>> positional_include_min_check = pa.Check.in_range(0, 1, True)
        >>> positional_include_min_max_check = pa.Check.in_range(0, 1, True, True)
        >>> keyword_check = pa.Check.in_range(min_value=0, max_value=1)
        >>> keyword_include_min_check = pa.Check.in_range(min_value=0, max_value=1, include_min=True)
        >>> keyword_include_min_max_check = pa.Check.in_range(min_value=0, max_value=1, include_min=True, include_max=True)
        """
        # Handle positional arguments for backward compatibility
        # in_range(0, 1) or in_range(0, 1, True, False) should work
        # Track whether values were provided (vs being default None)
        min_value_provided = min_value is not None
        max_value_provided = max_value is not None

        if len(args) >= 2:
            min_value = args[0]
            max_value = args[1]
            min_value_provided = True
            max_value_provided = True
        elif len(args) == 1:
            # If only one positional arg is provided without keyword args,
            # raise TypeError to match original behavior
            if not min_value_provided and not max_value_provided:
                raise TypeError(
                    "in_range() missing required argument: 'max_value'"
                )
            # One positional arg with one keyword arg
            if not min_value_provided:
                min_value = args[0]
                min_value_provided = True
            elif not max_value_provided:
                max_value = args[0]
                max_value_provided = True
        if len(args) >= 3:
            include_min = args[2]
        if len(args) >= 4:
            include_max = args[3]

        # Check for missing required arguments
        if not min_value_provided and not max_value_provided:
            raise TypeError(
                "in_range() missing required arguments: 'min_value' and 'max_value'"
            )
        if not min_value_provided:
            raise TypeError(
                "in_range() missing required argument: 'min_value'"
            )
        if not max_value_provided:
            raise TypeError(
                "in_range() missing required argument: 'max_value'"
            )

        # Check for invalid None values (explicitly passed)
        if min_value is None:
            raise ValueError("min_value must not be None")
        if max_value is None:
            raise ValueError("max_value must not be None")
        if max_value < min_value or (  # type: ignore
            min_value == max_value and (not include_min or not include_max)
        ):
            raise ValueError(
                f"The combination of min_value = {min_value} and "
                f"max_value = {max_value} defines an empty interval!"
            )
        return cls.from_builtin_check_name(
            "in_range",
            kwargs,
            error=f"in_range({min_value}, {max_value})",
            defaults={"determined_by_unique": True},
            min_value=min_value,
            max_value=max_value,
            include_min=include_min,
            include_max=include_max,
        )

    @classmethod
    def isin(
        cls, *args, allowed_values: Iterable | None = None, **kwargs
    ) -> "Check":
        """Ensure only allowed values occur within a series.

        This checks whether all elements of a data object
        are part of the set of elements of allowed values. If allowed
        values is a string, the set of elements consists of all distinct
        characters of the string. Thus only single characters which occur
        in allowed_values at least once can meet this condition. If you
        want to check for substrings use :meth:`Check.str_contains`.

        :param args: Positional arguments. If a single list/tuple is provided, it
            represents the allowed values. If multiple values are provided, they
            represent the allowed values.
        :param allowed_values: The set of allowed values. May be any iterable.
        :param kwargs: key-word arguments passed into the `Check` initializer.

        :example:

        >>> import pandera as pa
        >>>
        >>> positional_check = pa.Check.isin([1, 2, 3])
        >>> positional_values_check = pa.Check.isin(1, 2, 3)
        >>> keyword_check = pa.Check.isin(allowed_values=[1, 2, 3])
        >>> keyword_values_check = pa.Check.isin(allowed_values=[1, 2, 3])
        """
        values: Iterable
        if allowed_values is not None:
            values = allowed_values
        elif len(args) == 1 and hasattr(args[0], "__iter__"):
            # Single iterable passed as positional arg (including strings)
            values = args[0]
        elif args:
            # Multiple values passed as positional args
            values = args
        else:
            raise ValueError(
                "Argument allowed_values must be provided. "
                "Use Check.isin([1, 2, 3]) or Check.isin(allowed_values=[1, 2, 3])"
            )
        try:
            allowed_values_mod = frozenset(values)
        except TypeError as exc:
            raise ValueError(
                f"Argument allowed_values must be iterable. Got {values}"
            ) from exc
        return cls.from_builtin_check_name(
            "isin",
            kwargs,
            error=f"isin({values})",
            defaults={"determined_by_unique": True},
            statistics={"allowed_values": values},
            allowed_values=allowed_values_mod,
        )

    @classmethod
    def notin(
        cls, *args, forbidden_values: Iterable | None = None, **kwargs
    ) -> "Check":
        """Ensure some defined values don't occur within a series.

        Like :meth:`Check.isin` this check operates on single characters if
        it is applied on strings. If forbidden_values is a string, it is
        understood as set of prohibited characters. Any string of length > 1
        can't be in it by design.

        :param args: Positional arguments. If a single list/tuple is provided, it
            represents the forbidden values. If multiple values are provided, they
            represent the forbidden values.
        :param forbidden_values: The set of values which should not occur. May
            be any iterable.
        :param raise_warning: if True, check raises SchemaWarning instead of
            SchemaError on validation.

        :example:

        >>> import pandera as pa
        >>>
        >>> positional_check = pa.Check.notin([1, 2, 3])
        >>> positional_values_check = pa.Check.notin(1, 2, 3)
        >>> keyword_check = pa.Check.notin(forbidden_values=[1, 2, 3])
        """
        values: Iterable
        if forbidden_values is not None:
            values = forbidden_values
        elif len(args) == 1 and hasattr(args[0], "__iter__"):
            # Single iterable passed as positional arg (including strings)
            values = args[0]
        elif args:
            # Multiple values passed as positional args
            values = args
        else:
            raise ValueError(
                "Argument forbidden_values must be provided. "
                "Use Check.notin([1, 2, 3]) or Check.notin(forbidden_values=[1, 2, 3])"
            )
        try:
            forbidden_values_mod = frozenset(values)
        except TypeError as exc:
            raise ValueError(
                f"Argument forbidden_values must be iterable. Got {values}"
            ) from exc
        return cls.from_builtin_check_name(
            "notin",
            kwargs,
            error=f"notin({values})",
            defaults={"determined_by_unique": True},
            statistics={"forbidden_values": values},
            forbidden_values=forbidden_values_mod,
        )

    @classmethod
    def str_matches(cls, pattern: Union[str, re.Pattern], **kwargs) -> "Check":
        """Ensure that strings start with regular expression match.

        :param pattern: Regular expression pattern to use for matching
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        try:
            re.compile(pattern)
        except TypeError as exc:
            raise ValueError(
                f'pattern="{pattern}" cannot be compiled as regular expression'
            ) from exc
        return cls.from_builtin_check_name(
            "str_matches",
            kwargs,
            error=f"str_matches('{pattern}')",
            defaults={"determined_by_unique": True},
            statistics={"pattern": pattern},
            pattern=pattern,
        )

    @classmethod
    def str_contains(
        cls, pattern: Union[str, re.Pattern], **kwargs
    ) -> "Check":
        """Ensure that a pattern can be found within each row.

        :param pattern: Regular expression pattern to use for searching
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        try:
            re.compile(pattern)
        except TypeError as exc:
            raise ValueError(
                f'pattern="{pattern}" cannot be compiled as regular expression'
            ) from exc
        return cls.from_builtin_check_name(
            "str_contains",
            kwargs,
            error=f"str_contains('{pattern}')",
            defaults={"determined_by_unique": True},
            statistics={"pattern": pattern},
            pattern=pattern,
        )

    @classmethod
    def str_startswith(cls, string: str, **kwargs) -> "Check":
        """Ensure that all values start with a certain string.

        :param string: String all values should start with
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """

        return cls.from_builtin_check_name(
            "str_startswith",
            kwargs,
            error=f"str_startswith('{string}')",
            defaults={"determined_by_unique": True},
            string=string,
        )

    @classmethod
    def str_endswith(cls, string: str, **kwargs) -> "Check":
        """Ensure that all values end with a certain string.

        :param string: String all values should end with
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return cls.from_builtin_check_name(
            "str_endswith",
            kwargs,
            error=f"str_endswith('{string}')",
            defaults={"determined_by_unique": True},
            string=string,
        )

    @classmethod
    def str_length(
        cls,
        *args,
        min_value: int | None = None,
        max_value: int | None = None,
        exact_value: int | None = None,
        **kwargs,
    ) -> "Check":
        """Ensure that the length of strings is within a specified range.

        This method supports multiple calling conventions:

        .. code-block:: python

            Check.str_length(5)  # exact length of 5
            Check.str_length(1, 5)  # length between 1 and 5 (inclusive)
            Check.str_length(min_value=1, max_value=5)  # same as above
            Check.str_length(min_value=1)  # length >= 1
            Check.str_length(max_value=5)  # length <= 5

        :param args: Positional arguments. If one value is provided, it
            represents the exact length. If two values are provided, they
            represent min_value and max_value respectively.
        :param min_value: Minimum length of strings (default: no minimum)
        :param max_value: Maximum length of strings (default: no maximum)
        :param exact_value: Exact length of strings. (default: no exact value)
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        if args and not (
            min_value is None and max_value is None and exact_value is None
        ):
            raise ValueError(
                "str_length() got length arguments both positionally and as "
                "keywords; pass them one way only"
            )
        if len(args) == 1:
            # Single positional arg means exact length
            exact_value = args[0]
        elif len(args) == 2:
            # Two positional args means min and max
            min_value = args[0]
            max_value = args[1]
        elif len(args) > 2:
            raise ValueError(
                "str_length accepts at most 2 positional arguments "
                f"(min_value, max_value), got {len(args)}"
            )

        if exact_value is not None and not (
            min_value is None and max_value is None
        ):
            raise ValueError(
                "exact_value cannot be combined with min_value or max_value"
            )
        if exact_value is not None:
            return cls.from_builtin_check_name(
                "str_length",
                kwargs,
                error=f"str_length({exact_value})",
                defaults={"determined_by_unique": True},
                exact_value=exact_value,
            )

        if min_value is None and max_value is None:
            raise ValueError(
                "At least a minimum or a maximum need to be specified. Got "
                "None."
            )
        # Both bounds are inclusive here, so only max < min is empty. Without
        # this the check builds and then fails every string, which reads as a
        # data problem rather than a transposed pair of arguments. in_range
        # refuses the same mistake.
        if (
            min_value is not None
            and max_value is not None
            and max_value < min_value
        ):
            raise ValueError(
                f"The combination of min_value = {min_value} and "
                f"max_value = {max_value} defines an empty interval!"
            )
        return cls.from_builtin_check_name(
            "str_length",
            kwargs,
            error=f"str_length({min_value}, {max_value})",
            defaults={"determined_by_unique": True},
            min_value=min_value,
            max_value=max_value,
            exact_value=exact_value,
        )

    @classmethod
    def unique_values_eq(cls, values: Iterable, **kwargs) -> "Check":
        """Ensure that unique values in the data object contain all values.

        .. note::
            In contrast with :func:`isin`, this check makes sure that all the
            items in the ``values`` iterable are contained within the series.

        :param values: The set of values that must be present. May be any iterable.
        """
        try:
            values_mod = frozenset(values)
        except TypeError as exc:
            raise ValueError(
                f"Argument values must be iterable. Got {values}"
            ) from exc
        return cls.from_builtin_check_name(
            "unique_values_eq",
            kwargs,
            error=f"unique_values_eq({values})",
            defaults={"determined_by_unique": True},
            statistics={"values": values_mod},
            values=values_mod,
        )

    @classmethod
    def has_dims(
        cls,
        dims: Union[tuple[str, ...], list[str]],
        **kwargs,
    ) -> "Check":
        """Require dimension names (order-independent) on an xarray object.

        :param dims: Tuple or list of dimension name strings.

        Prefer :class:`~pandera.api.xarray.container.DataArraySchema` /
        :class:`~pandera.api.xarray.container.DatasetSchema` ``dims=`` when
        defining a schema; use this for dataset-level or ad hoc checks.
        """
        d_t = tuple(dims)
        return cls.from_builtin_check_name(
            "has_dims",
            kwargs,
            error=f"has_dims{d_t}",
            statistics={"dims": d_t},
            dims=d_t,
        )

    @classmethod
    def has_coords(
        cls,
        coords: Union[tuple[str, ...], list[str]],
        **kwargs,
    ) -> "Check":
        """Require coordinate names on an xarray object.

        :param coords: Tuple or list of coordinate name strings.

        Prefer schema ``coords=`` when declaring a full
        :class:`~pandera.api.xarray.container.DataArraySchema` /
        :class:`~pandera.api.xarray.container.DatasetSchema`.
        """
        c_t = tuple(coords)
        return cls.from_builtin_check_name(
            "has_coords",
            kwargs,
            error=f"has_coords{c_t}",
            statistics={"coords": c_t},
            coords=c_t,
        )

    @classmethod
    def has_attrs(
        cls,
        attrs: dict[str, Any],
        **kwargs,
    ) -> "Check":
        """Match key-value pairs on ``.attrs`` (xarray).

        :param attrs: Dictionary of attribute name-value pairs to require.

        Prefer schema ``attrs=`` on
        :class:`~pandera.api.xarray.container.DataArraySchema` /
        :class:`~pandera.api.xarray.container.DatasetSchema` when that is the
        primary contract.
        """
        return cls.from_builtin_check_name(
            "has_attrs",
            kwargs,
            error=f"has_attrs({attrs})",
            statistics={"attrs": attrs},
            attrs=attrs,
        )

    @classmethod
    def has_encoding(
        cls,
        encoding: dict[str, Any],
        **kwargs,
    ) -> "Check":
        """Match key-value pairs on ``.encoding`` (xarray).

        :param encoding: Dictionary of encoding key-value pairs
            to require.

        Prefer schema ``encoding=`` on
        :class:`~pandera.api.xarray.container.DataArraySchema` /
        :class:`~pandera.api.xarray.container.DatasetSchema`
        when that is the primary contract.
        """
        return cls.from_builtin_check_name(
            "has_encoding",
            kwargs,
            error=f"has_encoding({encoding})",
            statistics={"encoding": encoding},
            encoding=encoding,
        )

    @classmethod
    def ndim(cls, n: int, **kwargs) -> "Check":
        """Assert dimensionality (``DataArray.ndim`` or ``len(Dataset.dims)``).

        Often redundant with an explicit ``dims=`` tuple on the schema; kept for
        dataset-level checks and parity with a single scalar constraint.
        """
        return cls.from_builtin_check_name(
            "ndim",
            kwargs,
            error=f"ndim({n})",
            statistics={"n": n},
            n=n,
        )

    @classmethod
    def dim_size(cls, dim: str, size: int, **kwargs) -> "Check":
        """Assert ``data.sizes[dim] == size``.

        Prefer schema ``sizes={dim: size}`` when defining a
        :class:`~pandera.api.xarray.container.DataArraySchema` or
        :class:`~pandera.api.xarray.container.DatasetSchema`.
        """
        return cls.from_builtin_check_name(
            "dim_size",
            kwargs,
            error=f"dim_size({dim!r}, {size})",
            statistics={"dim": dim, "size": size},
            dim=dim,
            size=size,
        )

    @classmethod
    def is_monotonic(
        cls,
        dim: str,
        increasing: bool = True,
        **kwargs,
    ) -> "Check":
        """Assert a 1-D coordinate is strictly monotonic along ``dim``.

        This is a **value** constraint on coordinate labels, not usually expressed
        by ``dims`` / ``sizes`` alone.
        """
        return cls.from_builtin_check_name(
            "is_monotonic",
            kwargs,
            error=f"is_monotonic({dim!r}, increasing={increasing})",
            statistics={"dim": dim, "increasing": increasing},
            dim=dim,
            increasing=increasing,
        )

    @classmethod
    def no_duplicates_in_coord(cls, coord: str, **kwargs) -> "Check":
        """Assert coordinate values are unique.

        A **value**-level constraint on the coordinate index; not implied by
        schema ``dims`` or ``coords`` presence alone.
        """
        return cls.from_builtin_check_name(
            "no_duplicates_in_coord",
            kwargs,
            error=f"no_duplicates_in_coord({coord!r})",
            statistics={"coord": coord},
            coord=coord,
        )

    # ------------------------------------------------------------------
    # CF (Climate & Forecast) convention checks
    # ------------------------------------------------------------------

    @classmethod
    def cf_standard_name(
        cls,
        expected_name: str,
        **kwargs,
    ) -> "Check":
        """Require ``standard_name`` attr equals *expected_name*.

        Lightweight CF check that inspects
        ``.attrs["standard_name"]`` without requiring
        ``cf_xarray``.
        """
        return cls.from_builtin_check_name(
            "cf_standard_name",
            kwargs,
            error=f"cf_standard_name({expected_name!r})",
            statistics={"expected_name": expected_name},
            expected_name=expected_name,
        )

    @classmethod
    def cf_units(
        cls,
        expected_units: str,
        **kwargs,
    ) -> "Check":
        """Require ``units`` attr equals *expected_units*.

        Lightweight CF check that inspects ``.attrs["units"]``
        without requiring ``cf_xarray``.
        """
        return cls.from_builtin_check_name(
            "cf_units",
            kwargs,
            error=f"cf_units({expected_units!r})",
            statistics={
                "expected_units": expected_units,
            },
            expected_units=expected_units,
        )

    @classmethod
    def cf_has_standard_names(
        cls,
        names: Union[tuple[str, ...], list[str]],
        **kwargs,
    ) -> "Check":
        """Require ``cf_xarray`` can resolve each standard name.

        Needs ``cf_xarray`` installed. Each name must be
        resolvable via ``data.cf[name]``.
        """
        n_t = tuple(names)
        return cls.from_builtin_check_name(
            "cf_has_standard_names",
            kwargs,
            error=f"cf_has_standard_names({n_t})",
            statistics={"names": n_t},
            names=n_t,
        )

    @classmethod
    def cf_has_cell_methods(
        cls,
        expected: str,
        **kwargs,
    ) -> "Check":
        """Require ``cell_methods`` attr equals *expected*.

        Lightweight CF check that inspects
        ``.attrs["cell_methods"]``.
        """
        return cls.from_builtin_check_name(
            "cf_has_cell_methods",
            kwargs,
            error=f"cf_has_cell_methods({expected!r})",
            statistics={"expected": expected},
            expected=expected,
        )

    # Aliases
    # -------

    @classmethod
    def compare_columns(
        cls, left: Hashable, operator: str, right: Hashable, **kwargs
    ) -> "Check":
        """Ensure that a comparison between two columns holds in every row.

        This is a dataframe-level check, and the serializable form of the
        checks created with :class:`~pandera.api.checks.CompareColumns`, which
        is the more convenient way to write it.

        If ``ignore_na=True`` (default), rows where either column is null
        pass. If ``ignore_na=False``, these rows fail for every operator.

        :param left: name of the column on the left side of the comparison.
        :param operator: one of ``"equal_to"``, ``"not_equal_to"``,
            ``"greater_than"``, ``"greater_than_or_equal_to"``,
            ``"less_than"`` or ``"less_than_or_equal_to"``.
        :param right: name of the column on the right side of the comparison.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        if operator not in COLUMN_COMPARISONS:
            raise ValueError(
                f"operator must be one of {list(COLUMN_COMPARISONS)}, "
                f"got {operator!r}"
            )
        ignore_na = kwargs.get("ignore_na", True)
        statistics = {"left": left, "operator": operator, "right": right}
        if not ignore_na:
            # The check function needs this value, so it has to be passed back
            # to this method when the check is deserialized.
            statistics["ignore_na"] = ignore_na
        return cls.from_builtin_check_name(
            "compare_columns",
            kwargs,
            error=f"compare_columns({left}, {operator}, {right})",
            statistics=statistics,
            left=left,
            operator=operator,
            right=right,
            nulls_pass=ignore_na,
        )

    @classmethod
    def eq(cls, value: Any, **kwargs) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.equal_to`"""
        return cls.equal_to(value, **kwargs)

    @classmethod
    def ne(cls, value: Any, **kwargs) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.not_equal_to`"""
        return cls.not_equal_to(value, **kwargs)

    @classmethod
    def gt(cls, min_value: Any, **kwargs) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.greater_than`"""
        return cls.greater_than(min_value, **kwargs)

    @classmethod
    def ge(cls, min_value: Any, **kwargs) -> "Check":
        """
        Alias of :meth:`~pandera.api.checks.Check.greater_than_or_equal_to`
        """
        return cls.greater_than_or_equal_to(min_value, **kwargs)

    @classmethod
    def lt(cls, max_value: Any, **kwargs) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.less_than`"""
        return cls.less_than(max_value, **kwargs)

    @classmethod
    def le(cls, max_value: Any, **kwargs) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.less_than_or_equal_to`"""
        return cls.less_than_or_equal_to(max_value, **kwargs)

    @classmethod
    def between(
        cls,
        min_value: T,
        max_value: T,
        include_min: bool = True,
        include_max: bool = True,
        **kwargs,
    ) -> "Check":
        """Alias of :meth:`~pandera.api.checks.Check.in_range`"""
        return cls.in_range(
            min_value,
            max_value,
            include_min,
            include_max,
            **kwargs,
        )


class CompareColumns:
    """Create dataframe-level checks that compare two columns row by row.

    Each method returns a :class:`~pandera.api.checks.Check` to pass to the
    ``checks`` argument of a ``DataFrameSchema``. By default, rows where either
    column is null are ignored. Pass ``ignore_na=False`` to make them fail.

    .. warning:: This API is experimental and may change.

    :example:

    >>> import pandas as pd
    >>> import pandera.pandas as pa
    >>>
    >>> schema = pa.DataFrameSchema(
    ...     columns={"low": pa.Column(float), "high": pa.Column(float)},
    ...     checks=pa.CompareColumns("low").less_than_or_equal_to("high"),
    ... )
    >>> schema.validate(pd.DataFrame({"low": [1.0, 2.0], "high": [1.5, 2.0]}))
       low  high
    0  1.0   1.5
    1  2.0   2.0
    """

    def __init__(self, column: Hashable) -> None:
        """Select the column on the left side of the comparison.

        :param column: name of the column.
        """
        self.column = column

    def equal_to(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are equal to ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(self.column, "equal_to", other, **kwargs)

    def not_equal_to(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are different from ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(
            self.column, "not_equal_to", other, **kwargs
        )

    def greater_than(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are strictly greater than ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(
            self.column, "greater_than", other, **kwargs
        )

    def greater_than_or_equal_to(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are greater than or equal to ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(
            self.column, "greater_than_or_equal_to", other, **kwargs
        )

    def less_than(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are strictly less than ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(self.column, "less_than", other, **kwargs)

    def less_than_or_equal_to(self, other: Hashable, **kwargs) -> Check:
        """Ensure values are less than or equal to ``other`` in the same row.

        :param other: name of the column to compare with.
        :param kwargs: key-word arguments passed into the `Check` initializer.
        """
        return Check.compare_columns(
            self.column, "less_than_or_equal_to", other, **kwargs
        )
