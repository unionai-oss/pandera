"""Benchmarks for adding missing pandas columns."""

import pandas as pd

from pandera.pandas import Column, DataFrameSchema


class AddMissingColumns:
    """Fill defaults for a wide schema with a sparse input frame."""

    params = [100, 1000, 5000]
    param_names = ["width"]

    def setup(self, width):
        self.schema = DataFrameSchema(
            {f"c{i}": Column(default=0) for i in range(width)},
            add_missing_columns=True,
        )
        self.df = pd.DataFrame({f"c{i}": [i] for i in range(0, width, 10)})
        self.backend = self.schema.get_backend(self.df)
        self.info = self.backend.collect_column_info(self.df, self.schema)

    def time_add_missing_columns(self, width):
        self.backend.add_missing_columns(self.df, self.schema, self.info)
