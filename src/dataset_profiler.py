import pandas as pd
import numpy as np


def profile_dataset(df):

    profiles = {}

    total_rows = len(df)

    for col in df.columns:

        column = df[col]

        profile = {

            "dtype":
            str(column.dtype),

            "missing_count":
            int(column.isnull().sum()),

            "missing_pct":
            round(
                column.isnull().mean() * 100,
                2
            ),

            "unique_count":
            int(column.nunique()),

            "unique_ratio":
            round(
                column.nunique() /
                max(total_rows, 1),
                4
            )
        }

        # ==================================
        # NUMERICAL PROFILE
        # ==================================

        if pd.api.types.is_numeric_dtype(
            column
        ):

            profile.update({

                "mean":
                round(
                    float(column.mean()),
                    4
                )
                if column.notnull().any()
                else None,

                "median":
                round(
                    float(column.median()),
                    4
                )
                if column.notnull().any()
                else None,

                "std":
                round(
                    float(column.std()),
                    4
                )
                if column.notnull().any()
                else None,

                "min":
                float(column.min())
                if column.notnull().any()
                else None,

                "max":
                float(column.max())
                if column.notnull().any()
                else None,

                "skew":
                round(
                    float(column.skew()),
                    4
                )
                if column.notnull().any()
                else None
            })

        # ==================================
        # CATEGORICAL PROFILE
        # ==================================

        else:

            mode_values = (
                column.mode()
            )

            profile.update({

                "top_category":
                str(mode_values.iloc[0])
                if len(mode_values) > 0
                else None,

                "top_frequency":
                int(
                    column.value_counts()
                    .iloc[0]
                )
                if column.notnull().any()
                else None
            })

        # ==================================
        # MEMORY USAGE
        # ==================================

        profile["memory_kb"] = round(
            column.memory_usage(
                deep=True
            ) / 1024,
            2
        )

        # ==================================
        # CONSTANT COLUMN FLAG
        # ==================================

        profile["is_constant"] = (
            column.nunique() <= 1
        )

        # ==================================
        # HIGH CARDINALITY FLAG
        # ==================================

        profile["is_high_cardinality"] = (
            profile["unique_ratio"] > 0.95
        )

        profiles[col] = profile

    return profiles