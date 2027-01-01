"""Pandera type annotations for PySpark.

`DataFrame` is the `pyspark.sql.DataFrame` annotation: that is the frame a
PySpark job actually holds, and it is what editors and type checkers should
resolve. The pandas-on-Spark frame the module used to export keeps its own
name, `PandasOnSparkDataFrame`, so code that annotates a pandas API on Spark
frame can still say so.
"""

from typing import TYPE_CHECKING, Generic, TypeVar

from pandera.typing.common import (
    DataFrameBase,
    GenericDtype,
    IndexBase,
    SeriesBase,
)
from pandera.typing.pandas import DataFrameModel, _GenericAlias

try:
    import pyspark.pandas as ps

    PYSPARK_INSTALLED = True
except (ImportError, AttributeError):  # pragma: no cover
    # AttributeError can occur when pyspark is installed but incompatible
    # with the current pandas version
    PYSPARK_INSTALLED = False


if TYPE_CHECKING:
    T = TypeVar("T")  # pragma: no cover
else:
    T = DataFrameModel


if PYSPARK_INSTALLED:

    class PandasOnSparkDataFrame(DataFrameBase, ps.DataFrame, Generic[T]):
        """
        Representation of pyspark.pandas.DataFrame, only used for type
        annotation.

        Renamed from `DataFrame` in 0.8.0; `DataFrame` in this module is the
        `pyspark.sql.DataFrame` annotation.
        """

        def __class_getitem__(cls, item):
            """Define this to override's pyspark.pandas generic type."""
            return _GenericAlias(cls, item)

    class Series(SeriesBase, ps.Series, Generic[GenericDtype]):  # type: ignore [misc]  # noqa
        """Representation of pandas.Series, only used for type annotation.

        *new in 0.8.0*
        """

        def __class_getitem__(cls, item):
            """Define this to override pyspark.pandas generic type"""
            return _GenericAlias(cls, item)

    class Index(IndexBase, ps.Index, Generic[GenericDtype]):
        """Representation of pandas.Index, only used for type annotation.

        *new in 0.8.0*
        """


if PYSPARK_INSTALLED:
    try:
        # The frame a PySpark job holds: `pyspark.sql.DataFrame`.
        from pandera.typing.pyspark_sql import DataFrame  # noqa: F401
    except ImportError:  # pragma: no cover - pyspark.sql missing or unusable
        DataFrame = PandasOnSparkDataFrame  # type: ignore [assignment,misc]
