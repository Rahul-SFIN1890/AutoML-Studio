import pandas as pd
import numpy as np

from sklearn.feature_selection import (
    mutual_info_regression,
    mutual_info_classif
)


def select_features(
    X,
    y,
    task_type,
    missing_threshold=50,
    correlation_threshold=0.90,
    top_k=30
):

    selected_df = X.copy()

    removed_features = []

    # ======================================
    # METADATA
    # ======================================

    high_missing_features = []

    constant_features = []

    near_constant_features = []

    correlated_features = []

    correlation_matrix = pd.DataFrame()

    selection_metadata = {}

    # ======================================
    # REMOVE HIGH MISSING FEATURES
    # ======================================

    missing_pct = (
        selected_df
        .isnull()
        .mean()
        * 100
    )

    high_missing = (
        missing_pct[
            missing_pct >
            missing_threshold
        ]
        .index
        .tolist()
    )

    if len(high_missing) > 0:

        selected_df = selected_df.drop(
            columns=high_missing,
            errors="ignore"
        )

        removed_features.extend(
            high_missing
        )

    # ======================================
    # REMOVE CONSTANT FEATURES
    # ======================================

    constant_features = []

    for col in selected_df.columns:

        if (
            selected_df[col]
            .nunique()
            <= 1
        ):

            constant_features.append(
                col
            )

    if len(constant_features) > 0:

        selected_df = selected_df.drop(
            columns=constant_features,
            errors="ignore"
        )

        removed_features.extend(
            constant_features
        )

    # ======================================
    # REMOVE NEAR CONSTANT FEATURES
    # ======================================

    near_constant = []

    for col in selected_df.columns:

        top_freq = (
            selected_df[col]
            .value_counts(
                normalize=True
            )
            .max()
        )

        if top_freq > 0.98:

            near_constant.append(
                col
            )

    if len(near_constant) > 0:

        selected_df = selected_df.drop(
            columns=near_constant,
            errors="ignore"
        )

        removed_features.extend(
            near_constant
        )

    # ======================================
    # CORRELATION FILTER
    # ======================================

    numeric_df = (
        selected_df
        .select_dtypes(
            include=np.number
        )
    )

    correlated_features = []

    if numeric_df.shape[1] > 1:

        corr_matrix = (
            numeric_df
            .corr()
            .abs()
        )

        upper_triangle = (
            corr_matrix.where(
                np.triu(
                    np.ones(
                        corr_matrix.shape
                    ),
                    k=1
                ).astype(bool)
            )
        )

        correlated_features = [

            column

            for column in
            upper_triangle.columns

            if any(
                upper_triangle[
                    column
                ] >
                correlation_threshold
            )
        ]

    if len(correlated_features) > 0:

        selected_df = selected_df.drop(
            columns=correlated_features,
            errors="ignore"
        )

        removed_features.extend(
            correlated_features
        )

    # ======================================
    # MUTUAL INFORMATION
    # ======================================

    feature_scores = pd.DataFrame()

    try:

        X_filled = (
            selected_df
            .fillna(0)
        )

        if "Regression" in task_type:

            scores = (
                mutual_info_regression(
                    X_filled,
                    y,
                    random_state=42
                )
            )

        else:

            scores = (
                mutual_info_classif(
                    X_filled,
                    y,
                    random_state=42
                )
            )

        feature_scores = pd.DataFrame({

            "feature":
            selected_df.columns,

            "score":
            scores

        }).sort_values(

            "score",
            ascending=False
        )

        selected_features = (
            feature_scores
            .head(top_k)
            ["feature"]
            .tolist()
        )

        selected_df = (
            selected_df[
                selected_features
            ]
        )

    except Exception as e:

        feature_scores = pd.DataFrame({

            "feature":
            selected_df.columns,

            "score":
            np.zeros(
                len(selected_df.columns)
            )
        })

        selected_features = (
            selected_df.columns.tolist()
        )

    # ======================================
    # FEATURE SELECTION METADATA
    # ======================================

    selection_metadata = {

        "missing_threshold":
        missing_threshold,

        "correlation_threshold":
        correlation_threshold,

        "top_k":
        top_k,

        "input_features":
        X.columns.tolist(),

        "selected_features":
        selected_features,

        "removed_features":
        removed_features,

        "high_missing_features":
        high_missing,

        "constant_features":
        constant_features,

        "near_constant_features":
        near_constant,

        "correlated_features":
        correlated_features
    }
    # ======================================
    # RETURN
    # ======================================

    return {

        "selected_df":
        selected_df,

        "selected_features":
        selected_features,

        "removed_features":
        removed_features,

        "feature_scores":
        feature_scores,

        "correlation_matrix":
        corr_matrix if 'corr_matrix' in locals()
        else pd.DataFrame(),

        "selection_metadata":
        selection_metadata,

        "high_missing_features":
        high_missing,

        "constant_features":
        constant_features,

        "near_constant_features":
        near_constant,

        "correlated_features":
        correlated_features
    }