import pandas as pd
import numpy as np


def engineer_features(
    df,
    schema,
    eda_results=None
):

    engineered_df = df.copy()

    created_features = []

    dropped_features = []

    # ======================================
    # METADATA FOR PREDICTION
    # ======================================

    frequency_mappings = {}

    rare_category_map = {}

    log_transformed_columns = []

    text_feature_columns = []

    # ======================================
    # MISSING VALUE INDICATORS
    # ======================================

    for col in engineered_df.columns:

        missing_count = (
            engineered_df[col]
            .isnull()
            .sum()
        )

        if missing_count > 0:

            indicator_col = (
                f"{col}_missing"
            )

            engineered_df[
                indicator_col
            ] = (
                engineered_df[col]
                .isnull()
                .astype(int)
            )

            created_features.append(
                indicator_col
            )

    # ======================================
    # TEXT FEATURES
    # ======================================

    for col in engineered_df.columns:

        if (
            col in schema
            and
            schema[col][
                "semantic_type"
            ] == "text"
        ):

            length_col = (
                f"{col}_length"
            )

            word_col = (
                f"{col}_word_count"
            )

            engineered_df[
                length_col
            ] = (
                engineered_df[col]
                .astype(str)
                .str.len()
            )

            engineered_df[
                word_col
            ] = (
                engineered_df[col]
                .astype(str)
                .str.split()
                .str.len()
            )

            created_features.extend(
                [
                    length_col,
                    word_col
                ]
            )

            text_feature_columns.append(
                col
            )

    # ======================================
    # RARE CATEGORY GROUPING
    # ======================================

    for col in engineered_df.columns:

        if (
            col in schema
            and
            schema[col][
                "semantic_type"
            ] == "categorical"
        ):

            frequencies = (
                engineered_df[col]
                .value_counts(
                    normalize=True
                )
            )

            rare_categories = (
                frequencies[
                    frequencies < 0.01
                ]
                .index
            )

            rare_category_map[col] = list(
                rare_categories
            )

            if len(
                rare_categories
            ) > 0:

                engineered_df[col] = (
                    engineered_df[col]
                    .replace(
                        rare_categories,
                        "Other"
                    )
                )

    # ======================================
    # FREQUENCY ENCODING
    # ======================================

    for col in engineered_df.columns:

        if (
            col in schema
            and
            schema[col][
                "semantic_type"
            ] == "categorical"
        ):

            freq_map = (
                engineered_df[col]
                .value_counts()
                .to_dict()
            )

            frequency_mappings[col] = (
                freq_map
            )

            freq_col = (
                f"{col}_freq"
            )

            engineered_df[
                freq_col
            ] = (
                engineered_df[col]
                .map(freq_map)
                .fillna(0)
            )

            created_features.append(
                freq_col
            )

    # ======================================
    # LOG TRANSFORMATION
    # ======================================

    if eda_results:

        skew_report = (
            eda_results.get(
                "skew_report",
                pd.DataFrame()
            )
        )

        if not skew_report.empty:

            skewed_cols = (

                skew_report[
                    skew_report[
                        "skew"
                    ].abs() > 1
                ]["column"]
                .tolist()

            )

            for col in skewed_cols:

                if (
                    col
                    in engineered_df.columns
                ):

                    try:

                        log_col = (
                            f"{col}_log"
                        )

                        engineered_df[
                            log_col
                        ] = np.log1p(

                            engineered_df[col]
                            .clip(lower=0)

                        )

                        created_features.append(
                            log_col
                        )

                        log_transformed_columns.append(
                            col
                        )

                    except Exception:

                        pass

    # ======================================
    # FEATURE ENGINEERING METADATA
    # ======================================

    metadata = {

        "created_features":
        created_features,

        "dropped_features":
        dropped_features,

        "frequency_mappings":
        frequency_mappings,

        "rare_category_map":
        rare_category_map,

        "log_transformed_columns":
        log_transformed_columns,

        "text_feature_columns":
        text_feature_columns
    }

    # ======================================
    # RETURN
    # ======================================

    return {

        "engineered_df":
        engineered_df,

        "created_features":
        created_features,

        "dropped_features":
        dropped_features,

        "frequency_mappings":
        frequency_mappings,

        "rare_category_map":
        rare_category_map,

        "log_transformed_columns":
        log_transformed_columns,

        "text_feature_columns":
        text_feature_columns,

        "metadata":
        metadata
    }