"""Static type-checking coverage for pandas DataFrameModel return types."""

import pandas as pd

import pandera.pandas as pa
from pandera.typing import DataFrame, Series


class UserModel(pa.DataFrameModel):
    user_id: Series[int]
    name: Series[str]


def accepts_users(df: DataFrame[UserModel]) -> DataFrame[UserModel]:
    return df


raw_df = pd.DataFrame({"user_id": [1], "name": ["alice"]})

validated_df: DataFrame[UserModel] = UserModel.validate(raw_df)
constructed_df: DataFrame[UserModel] = UserModel(raw_df)
example_df: DataFrame[UserModel] = UserModel.example(size=1)
empty_df: DataFrame[UserModel] = UserModel.empty()

accepts_users(validated_df)
accepts_users(constructed_df)
accepts_users(example_df)
accepts_users(empty_df)

_col_from_constructed = constructed_df["user_id"]
_col_from_example = example_df["user_id"]
