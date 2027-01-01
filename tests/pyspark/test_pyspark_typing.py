"""The PySpark annotations point at the frame the job actually holds."""

import pyspark.pandas as ps
import pyspark.sql as pss

from pandera.typing import pyspark as pyspark_typing


def test_dataframe_is_the_spark_sql_frame():
    assert issubclass(pyspark_typing.DataFrame, pss.DataFrame)


def test_pandas_on_spark_frame_keeps_its_own_name():
    assert issubclass(pyspark_typing.PandasOnSparkDataFrame, ps.DataFrame)


def test_pandas_on_spark_frame_is_no_longer_the_default():
    assert not issubclass(pyspark_typing.DataFrame, ps.DataFrame)
