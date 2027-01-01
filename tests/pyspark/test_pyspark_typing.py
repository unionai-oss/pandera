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


def test_dataframe_is_the_pyspark_sql_annotation_itself():
    from pandera.typing import pyspark_sql

    assert pyspark_typing.DataFrame is pyspark_sql.DataFrame


def test_model_union_holds_both_frames():
    from pandera.api.pyspark import model as model_module

    assert model_module.PySparkPandasDataFrame in model_module.DataFrame.__args__
    assert model_module.PySparkSQLDataFrame in model_module.DataFrame.__args__
