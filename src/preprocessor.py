import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)


def preprocess_data(
    df,
    target_column=None,
    schema=None,
    task_type=None,
    prediction_mode=False
):

    # ======================================
    # TARGET
    # ======================================

    if prediction_mode:

        X = df.copy()

        y = None

    else:

        y = df[target_column].copy()

        X = df.drop(
            columns=[target_column]
        ).copy()

    # ======================================
    # TARGET QUALITY CHECK
    # ======================================

    original_rows = len(df)

    missing_target_rows = int(
        y.isna().sum()
    )

    missing_target_pct = round(

        missing_target_rows
        /
        max(original_rows, 1)
        * 100,

        2
    )

    # ======================================
    # REMOVE MISSING TARGET ROWS
    # ======================================

    valid_rows = y.notna()

    X = X.loc[
        valid_rows
    ].reset_index(drop=True)

    y = y.loc[
        valid_rows
    ].reset_index(drop=True)

    training_rows = len(y)
    # ======================================
    # CURRENCY CLEANING
    # ======================================

    for col in X.columns:

        if (
            schema[col]["semantic_type"]
            == "currency"
        ):

            X[col] = (
                X[col]
                .astype(str)
                .str.replace(
                    r"₹|Rs\.?|,",
                    "",
                    regex=True
                )
            )

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

    # ======================================
    # PERCENTAGE CLEANING
    # ======================================

    for col in X.columns:

        if (
            schema[col]["semantic_type"]
            == "percentage"
        ):

            X[col] = (
                X[col]
                .astype(str)
                .str.replace(
                    "%",
                    "",
                    regex=False
                )
            )

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

            X[col] = X[col] / 100

    # ======================================
    # BOOLEAN CLEANING
    # ======================================

    for col in X.columns:

        if (
            schema[col]["semantic_type"]
            == "boolean"
        ):

            X[col] = (
                X[col]
                .astype(str)
                .str.lower()
                .map(
                    {
                        "yes": 1,
                        "true": 1,
                        "1": 1,
                        "no": 0,
                        "false": 0,
                        "0": 0
                    }
                )
            )

    # ======================================
    # COLUMN GROUPS
    # ======================================

    numeric_cols = []

    categorical_cols = []

    datetime_cols = []

    text_cols = []

    drop_cols = []

    for col in X.columns:

        semantic_type = (
            schema[col]["semantic_type"]
        )

        if semantic_type in [
            "numeric",
            "currency",
            "percentage",
            "boolean"
        ]:

            numeric_cols.append(col)

        elif semantic_type == "categorical":

            categorical_cols.append(col)

        elif semantic_type == "datetime":

            datetime_cols.append(col)

        elif semantic_type == "text":

            text_cols.append(col)

        elif semantic_type == "identifier":

            drop_cols.append(col)

    # ======================================
    # DATETIME FEATURE EXTRACTION
    # ======================================

    for col in datetime_cols:

        X[col] = pd.to_datetime(
            X[col],
            errors="coerce"
        )

        X[f"{col}_year"] = (
            X[col].dt.year
        )

        X[f"{col}_month"] = (
            X[col].dt.month
        )

        X[f"{col}_day"] = (
            X[col].dt.day
        )

        X[f"{col}_weekday"] = (
            X[col].dt.weekday
        )

        numeric_cols.extend([
            f"{col}_year",
            f"{col}_month",
            f"{col}_day",
            f"{col}_weekday"
        ])

    # ======================================
    # DROP DATETIME COLUMNS
    # ======================================

    X = X.drop(
        columns=datetime_cols,
        errors="ignore"
    )

    # ======================================
    # SIMPLE TEXT FEATURES
    # ======================================

    for col in text_cols:

        X[f"{col}_length"] = (
            X[col]
            .astype(str)
            .str.len()
        )

        X[f"{col}_word_count"] = (
            X[col]
            .astype(str)
            .str.split()
            .str.len()
        )

        numeric_cols.extend([
            f"{col}_length",
            f"{col}_word_count"
        ])

    # ======================================
    # DROP TEXT COLUMNS
    # ======================================

    X = X.drop(
        columns=text_cols,
        errors="ignore"
    )

    # ======================================
    # DROP IDENTIFIERS
    # ======================================

    X = X.drop(
        columns=drop_cols,
        errors="ignore"
    )

    # ======================================
    # NUMERIC PIPELINE
    # ======================================

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # ======================================
    # CATEGORICAL PIPELINE
    # ======================================

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # ======================================
    # PREPROCESSOR
    # ======================================

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                numeric_cols
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_cols
            )
        ],
        remainder="drop"
    )

    # ======================================
    # TRANSFORM FEATURES
    # ======================================

    X_processed = (
        preprocessor.fit_transform(X)
    )

    # ======================================
    # FEATURE NAMES
    # ======================================

    try:

        feature_names = (
            preprocessor.get_feature_names_out()
        )

    except Exception:

        feature_names = [
            f"feature_{i}"
            for i in range(
                X_processed.shape[1]
            )
        ]

    # ======================================
    # PREPROCESSED DATAFRAME
    # ======================================

    processed_df = pd.DataFrame(
        X_processed,
        columns=feature_names
    )

    # ======================================
    # TARGET CLEANING
    # ======================================

    target_type = (
        schema[target_column]
        ["semantic_type"]
    )

    if target_type == "currency":

        y = (
            y.astype(str)
            .str.replace(
                r"₹|Rs\.?|,",
                "",
                regex=True
            )
        )

        y = pd.to_numeric(
            y,
            errors="coerce"
        )

    elif target_type == "percentage":

        y = (
            y.astype(str)
            .str.replace(
                "%",
                "",
                regex=False
            )
        )

        y = pd.to_numeric(
            y,
            errors="coerce"
        )

        y = y / 100

    # ======================================
    # REMOVE NaN CREATED DURING TARGET CLEANING
    # ======================================

    valid_rows = y.notna()

    X_processed = X_processed[valid_rows]

    processed_df = processed_df.loc[
        valid_rows
    ].reset_index(drop=True)

    y = y.loc[
        valid_rows
    ].reset_index(drop=True)

    training_rows = len(y)

    missing_target_rows = (
        original_rows - training_rows
    )

    missing_target_pct = round(

        missing_target_rows
        /
        max(original_rows, 1)
        * 100,

        2
    )
    # ======================================
    # TARGET ENCODING
    # ======================================

    label_encoder = None

    if (
        task_type != "Regression"
        and y.dtype == "object"
    ):

        label_encoder = (
            LabelEncoder()
        )

        y = label_encoder.fit_transform(y)

    print("=" * 80)
    print("PREPROCESSOR FINAL DEBUG")

    print("Processed X shape :", processed_df.shape)
    print("Target shape      :", y.shape)

    print("Target dtype      :", y.dtype)
    print("Target NaN        :", y.isna().sum())

    print("Target Index")
    print(y.index[:10])

    print("Target Sample")
    print(y.head(10))

    print("=" * 80)
    # ======================================
    # RETURN
    # ======================================

    return {

        "X_processed":
        X_processed,

        "processed_df":
        processed_df,

        "feature_names":
        feature_names,

        "y":
        y,

        "preprocessor":
        preprocessor,

        "label_encoder":
        label_encoder,

        "numeric_columns":
        numeric_cols,

        "categorical_columns":
        categorical_cols,

        "datetime_columns":
        datetime_cols,

        "text_columns":
        text_cols,

        "dropped_columns":
        drop_cols,

        "original_shape":
        df.shape,

        "processed_shape":
        X_processed.shape,

        "target_column":
        target_column,

        "task_type":
        task_type,

        "target_quality": {

            "original_rows":
            original_rows,

            "training_rows":
            training_rows,

            "removed_rows":
            missing_target_rows,

            "missing_target_pct":
            missing_target_pct
        }
    }
# ======================================
# PREPROCESS PREDICTION DATA
# ======================================


def preprocess_prediction_data(
    df,
    schema,
    preprocessor
):

    X = df.copy()

    # ======================================
    # CURRENCY CLEANING
    # ======================================

    for col in X.columns:

        if (

            col in schema

            and

            schema[col]["semantic_type"] == "currency"

        ):

            X[col] = (

                X[col]
                .astype(str)
                .str.replace(
                    r"[₹$,€£]",
                    "",
                    regex=True
                )
                .str.replace(
                    ",",
                    "",
                    regex=False
                )
                .replace(
                    "nan",
                    np.nan
                )
            )

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

    # ======================================
    # PERCENTAGE CLEANING
    # ======================================

    for col in X.columns:

        if (

            col in schema

            and

            schema[col]["semantic_type"] == "percentage"

        ):

            X[col] = (

                X[col]
                .astype(str)
                .str.replace(
                    "%",
                    "",
                    regex=False
                )
                .replace(
                    "nan",
                    np.nan
                )
            )

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

    # ======================================
    # BOOLEAN CLEANING
    # ======================================

    boolean_mapping = {

        "yes": 1,
        "true": 1,
        "y": 1,
        "1": 1,

        "no": 0,
        "false": 0,
        "n": 0,
        "0": 0

    }

    for col in X.columns:

        if (

            col in schema

            and

            schema[col]["semantic_type"] == "boolean"

        ):

            X[col] = (

                X[col]
                .astype(str)
                .str.lower()
                .map(boolean_mapping)
            )

    # ======================================
    # IDENTIFY COLUMN TYPES
    # ======================================

    datetime_cols = []

    text_cols = []

    drop_cols = []

    for col in X.columns:

        semantic = schema[col]["semantic_type"]

        if semantic == "datetime":

            datetime_cols.append(col)

        elif semantic == "text":

            text_cols.append(col)

        elif semantic == "identifier":

            drop_cols.append(col)

    # ======================================
    # DATETIME FEATURES
    # ======================================

    for col in datetime_cols:

        X[col] = pd.to_datetime(

            X[col],

            errors="coerce"

        )

        X[f"{col}_year"] = X[col].dt.year

        X[f"{col}_month"] = X[col].dt.month

        X[f"{col}_day"] = X[col].dt.day

        X[f"{col}_weekday"] = X[col].dt.weekday

    # ======================================
    # TEXT FEATURES
    # ======================================

    for col in text_cols:

        X[f"{col}_length"] = (

            X[col]
            .astype(str)
            .str.len()
        )

        X[f"{col}_word_count"] = (

            X[col]
            .astype(str)
            .str.split()
            .str.len()
        )

    # ======================================
    # DROP ORIGINAL COLUMNS
    # ======================================

    X = X.drop(

        columns=datetime_cols,

        errors="ignore"

    )

    X = X.drop(

        columns=text_cols,

        errors="ignore"

    )

    X = X.drop(

        columns=drop_cols,

        errors="ignore"

    )

    # ======================================
    # APPLY TRAINED PREPROCESSOR
    # ======================================

    X_processed = preprocessor.transform(
        X
    )

    feature_names = (

        preprocessor.get_feature_names_out()

    )

    processed_df = pd.DataFrame(

        X_processed,

        columns=feature_names,

        index=df.index

    )

    return {

        "processed_df":
        processed_df,

        "feature_names":
        feature_names

    }