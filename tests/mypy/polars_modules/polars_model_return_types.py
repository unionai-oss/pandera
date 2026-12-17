"""Static type-checking coverage for Polars DataFrameModel return types."""

import polars as pl

import pandera.polars as pa
from pandera.typing.polars import DataFrame, LazyFrame


class UserModel(pa.DataFrameModel):
    user_id: int
    name: str


def accepts_df(df: DataFrame[UserModel]) -> pl.Series:
    return df["user_id"]


def accepts_lf(lf: LazyFrame[UserModel]) -> pl.DataFrame:
    return lf.collect()


raw_df = pl.DataFrame({"user_id": [1], "name": ["alice"]})
raw_lf = pl.LazyFrame({"user_id": [1], "name": ["alice"]})

validated_df: DataFrame[UserModel] = UserModel.validate(raw_df)
validated_lf: LazyFrame[UserModel] = UserModel.validate(raw_lf)
constructed_df: DataFrame[UserModel] = UserModel(raw_df)
constructed_lf: LazyFrame[UserModel] = UserModel(raw_lf)
example_df: DataFrame[UserModel] = UserModel.example(size=1)
empty_df: DataFrame[UserModel] = UserModel.empty()

accepts_df(validated_df)
accepts_lf(validated_lf)
accepts_df(constructed_df)
accepts_lf(constructed_lf)
accepts_df(example_df)
accepts_df(empty_df)
