import pandas as pd
import numpy as np


# ======================================
# EDA
# ======================================

def perform_eda(
    df,
    target_column,
    task_type,
    schema
):

    results = {}

    working_df = df.copy()

    # ======================================
    # CLEAN NUMERIC COLUMNS USING SCHEMA
    # ======================================

    numeric_columns = []

    for col in working_df.columns:

        semantic_type = schema[col][
            "semantic_type"
        ]

        if semantic_type in [

            "numeric",
            "currency",
            "percentage"

        ]:

            cleaned = (

                working_df[col]
                .astype(str)

                .str.replace(
                    r"[^\d\.\-]",
                    "",
                    regex=True
                )

            )

            working_df[col] = pd.to_numeric(

                cleaned,

                errors="coerce"

            )

            numeric_columns.append(col)

    # ======================================
    # MISSING VALUE REPORT
    # ======================================

    missing_report = pd.DataFrame({

        "column":

        working_df.columns,

        "missing_count":

        working_df.isnull().sum(),

        "missing_pct":

        round(

            working_df
            .isnull()
            .mean()
            * 100,

            2

        )

    })

    missing_report = (

        missing_report[
            missing_report[
                "missing_count"
            ] > 0
        ]

        .sort_values(

            "missing_pct",

            ascending=False

        )

    )

    results[
        "missing_report"
    ] = missing_report

    # ======================================
    # TARGET ANALYSIS
    # ======================================

    target = working_df[
        target_column
    ].copy()

    target_type = schema[
        target_column
    ][
        "semantic_type"
    ]

    if target_type in [

        "numeric",
        "currency",
        "percentage"

    ]:

        target = pd.to_numeric(

            target,

            errors="coerce"

        )

    if task_type == "Regression":

        target_analysis = {

            "mean":

            round(
                target.mean(),
                2
            ),

            "median":

            round(
                target.median(),
                2
            ),

            "std":

            round(
                target.std(),
                2
            ),

            "min":

            round(
                target.min(),
                2
            ),

            "max":

            round(
                target.max(),
                2
            ),

            "skew":

            round(
                target.skew(),
                2
            )

        }

    else:

        class_distribution = (

            target

            .value_counts(
                dropna=False
            )

        )

        target_analysis = {

            "classes":

            class_distribution.to_dict(),

            "majority_class_pct":

            round(

                class_distribution.max()

                /

                len(target)

                * 100,

                2

            )

        }

    results[
        "target_analysis"
    ] = target_analysis

    # ======================================
    # DATASET SUMMARY
    # ======================================

    results[
        "dataset_summary"
    ] = {

        "rows":

        len(
            working_df
        ),

        "columns":

        working_df.shape[1],

        "numeric_columns":

        len(
            numeric_columns
        ),

        "categorical_columns":

        len(

            working_df.columns

        ) -

        len(
            numeric_columns
        )

    }

    # ======================================
    # CORRELATION ANALYSIS
    # ======================================

    correlation_report = []

    if len(
        numeric_columns
    ) > 1:

        corr_matrix = (

            working_df[
                numeric_columns
            ]

            .corr()

            .abs()

        )

        upper_triangle = corr_matrix.where(

            np.triu(

                np.ones(
                    corr_matrix.shape
                ),

                k=1

            ).astype(bool)

        )

        for column in upper_triangle.columns:

            high_corr = upper_triangle[
                column
            ]

            for row in high_corr.index:

                value = high_corr.loc[
                    row
                ]

                if pd.notna(value):

                    if value > 0.85:

                        correlation_report.append({

                            "feature_1":

                            row,

                            "feature_2":

                            column,

                            "correlation":

                            round(
                                value,
                                3
                            )

                        })

    results[
        "correlation_report"
    ] = pd.DataFrame(
        correlation_report
    )

    # ======================================
    # FEATURE → TARGET CORRELATION
    # ======================================

    target_correlation = pd.DataFrame()

    if (
        task_type == "Regression"
        and target_column in numeric_columns
    ):

        try:

            corr_series = (

                working_df[
                    numeric_columns
                ]
                .corr()[
                    target_column
                ]
                .drop(
                    target_column,
                    errors="ignore"
                )
                .sort_values(
                    key=abs,
                    ascending=False
                )

            )

            target_correlation = pd.DataFrame({

                "feature":
                corr_series.index,

                "correlation":
                corr_series.values

            })

        except Exception:

            target_correlation = pd.DataFrame()

    results[
        "target_correlation"
    ] = target_correlation

    # ======================================
    # OUTLIER ANALYSIS
    # ======================================

    outlier_report = []

    for col in numeric_columns:

        try:

            q1 = (
                working_df[col]
                .quantile(0.25)
            )

            q3 = (
                working_df[col]
                .quantile(0.75)
            )

            iqr = q3 - q1

            lower = (
                q1 - 1.5 * iqr
            )

            upper = (
                q3 + 1.5 * iqr
            )

            outlier_count = int(

                (
                    (working_df[col] < lower)
                    |
                    (working_df[col] > upper)

                ).sum()

            )

            outlier_report.append({

                "column":
                col,

                "outlier_count":
                outlier_count,

                "outlier_pct":
                round(

                    outlier_count
                    /
                    max(len(working_df), 1)
                    * 100,

                    2

                )

            })

        except Exception:

            continue

    outlier_report = pd.DataFrame(
        outlier_report
    )

    if not outlier_report.empty:

        outlier_report = (
            outlier_report
            .sort_values(
                "outlier_pct",
                ascending=False
            )
        )

    results[
        "outlier_report"
    ] = outlier_report

    # ======================================
    # SKEWNESS ANALYSIS
    # ======================================

    skew_report = []

    for col in numeric_columns:

        try:

            skew_value = (
                working_df[col]
                .skew()
            )

            recommendation = (

                "Log Transformation Recommended"

                if abs(skew_value) > 1

                else

                "No Action Needed"

            )

            skew_report.append({

                "column":
                col,

                "skew":
                round(
                    skew_value,
                    2
                ),

                "recommendation":
                recommendation

            })

        except Exception:

            continue

    skew_report = pd.DataFrame(
        skew_report
    )

    if not skew_report.empty:

        skew_report = (
            skew_report
            .sort_values(
                "skew",
                key=abs,
                ascending=False
            )
        )

    results[
        "skew_report"
    ] = skew_report

    # ======================================
    # DATASET INSIGHTS
    # ======================================

    insights = []

    if not missing_report.empty:

        insights.append(

            f"{len(missing_report)} columns contain missing values."

        )

    if not correlation_report == []:

        insights.append(

            f"{len(correlation_report)} highly correlated feature pairs detected."

        )

    if not outlier_report.empty:

        high_outliers = (

            outlier_report[
                outlier_report[
                    "outlier_pct"
                ] > 5
            ]

        )

        if len(high_outliers) > 0:

            insights.append(

                f"{len(high_outliers)} columns contain significant outliers."

            )

    if not skew_report.empty:

        high_skew = (

            skew_report[
                skew_report[
                    "skew"
                ].abs() > 1
            ]

        )

        if len(high_skew) > 0:

            insights.append(

                f"{len(high_skew)} columns are highly skewed."

            )

    if task_type == "Regression":

        if not pd.isna(
            target_analysis["skew"]
        ):

            if abs(
                target_analysis["skew"]
            ) > 1:

                insights.append(

                    "Target variable is highly skewed."

                )

    else:

        if (

            target_analysis[
                "majority_class_pct"
            ] > 80

        ):

            insights.append(

                "Target classes appear imbalanced."

            )

    if len(insights) == 0:

        insights.append(

            "No major issues detected."

        )

    results[
        "insights"
    ] = insights

    # ======================================
    # EDA METADATA
    # ======================================

    results[
        "metadata"
    ] = {

        "target_column":
        target_column,

        "task_type":
        task_type,

        "numeric_columns":
        numeric_columns

    }

    # ======================================
    # RETURN
    # ======================================

    return results