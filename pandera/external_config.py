"""Configuration for external packages."""

import os


def _set_pyspark_environment_variables():
    """Sets environment variables for pyspark."""

    spark_local_ip = os.getenv("SPARK_LOCAL_IP")
    ignore_timezone = os.getenv("PYARROW_IGNORE_TIMEZONE")
    try:
        # try importing pyspark to see if it exists. This is important because the
        # pandera.typing module defines a Series type that inherits from
        # pandas.Series, and pyspark v1+ injects a __getitem__ method to pandas
        # Series and DataFrames to support type hinting:
        # https://spark.apache.org/docs/3.2.0/api/python/user_guide/pandas_on_spark/typehints.html#type-hinting-with-names

        if os.getenv("SPARK_LOCAL_IP") is None:
            os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
        if os.getenv("PYARROW_IGNORE_TIMEZONE") is None:
            os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

        from pandera._patch_numpy2 import _patch_numpy2

        _patch_numpy2()

        import pyspark.pandas
    except (ImportError, ModuleNotFoundError):
        # The variables have to be set before ``pyspark.pandas`` is imported,
        # because it reads them while importing pyarrow, so undo them here when
        # there is no usable pyspark. Leaving them set changes how pyarrow
        # converts every zoned datetime for the rest of the process, which
        # shifts the values by their UTC offset without raising.
        for name, previous in (
            ("SPARK_LOCAL_IP", spark_local_ip),
            ("PYARROW_IGNORE_TIMEZONE", ignore_timezone),
        ):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
