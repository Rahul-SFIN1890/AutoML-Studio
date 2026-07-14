import os
import time
import joblib
import pandas as pd
import sklearn

from datetime import datetime
from src.preprocessor import (
    preprocess_prediction_data
)

# ======================================
# SAVE MODEL BUNDLE
# ======================================


def save_model_bundle(
    model,
    preprocess_results,
    feature_engineering_results,
    feature_selection_results,
    schema,
    target_column,
    task_type,
    optimization_metric,
    training_rows,
    training_columns,
    save_path
):

    bundle = {

        # ==================================
        # MODEL
        # ==================================

        "model":
        model,

        # ==================================
        # PREPROCESSING
        # ==================================

        "preprocessor":
        preprocess_results["preprocessor"],

        "feature_names":
        preprocess_results["feature_names"],

        "label_encoder":
        preprocess_results["label_encoder"],

        # ==================================
        # FEATURE ENGINEERING
        # ==================================

        "feature_engineering":

        feature_engineering_results,

        # ==================================
        # FEATURE SELECTION
        # ==================================

        "feature_selection":

        feature_selection_results,

        "selected_features":

        feature_selection_results[
            "selected_features"
        ],

        # ==================================
        # DATASET
        # ==================================

        "schema":
        schema,

        "raw_columns":
        list(schema.keys()),

        "target_column":
        target_column,

        "training_feature_order": preprocess_results[
            "feature_names"
        ],

        "task_type":
        task_type,

        "optimization_metric":
        optimization_metric,

        # ==================================
        # TRAINING INFO
        # ==================================

        "training_info": {

            "rows":
            training_rows,

            "columns":
            training_columns,

            "timestamp":

            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "sklearn_version":
            sklearn.__version__,

            "automl_version":
            "1.0"
        }

    }

    os.makedirs(

        os.path.dirname(save_path),

        exist_ok=True

    )

    joblib.dump(

        bundle,

        save_path

    )

    return save_path

# ======================================
# LOAD MODEL BUNDLE
# ======================================


def load_model_bundle(

    model_path

):

    if not os.path.exists(

        model_path

    ):

        raise FileNotFoundError(

            f"Model bundle not found: {model_path}"

        )

    bundle = joblib.load(

        model_path

    )

    return bundle

# ======================================
# VALIDATE RAW DATASET
# ======================================


def validate_prediction_dataset(
    prediction_df,
    bundle
):

    raw_columns = bundle[
        "raw_columns"
    ]

    target_column = bundle[
        "target_column"
    ]

    # Target is not expected during prediction
    expected_columns = [

        col

        for col in raw_columns

        if col != target_column
    ]

    uploaded_columns = (
        prediction_df.columns.tolist()
    )

    missing_columns = [

        col

        for col in expected_columns

        if col not in uploaded_columns
    ]

    extra_columns = [

        col

        for col in uploaded_columns

        if col not in expected_columns
    ]

    return {

        "is_valid":
        len(missing_columns) == 0,

        "missing_columns":
        missing_columns,

        "extra_columns":
        extra_columns,

        "expected_columns":
        len(expected_columns),

        "uploaded_columns":
        len(uploaded_columns)
    }

# ======================================
# ALIGN RAW DATASET
# ======================================


def align_prediction_dataset(
    prediction_df,
    bundle
):

    raw_columns = bundle[
        "raw_columns"
    ]

    target_column = bundle[
        "target_column"
    ]

    expected_columns = [

        col

        for col in raw_columns

        if col != target_column
    ]

    aligned_df = prediction_df.copy()

    # Add missing columns
    for col in expected_columns:

        if col not in aligned_df.columns:

            aligned_df[col] = None

    # Remove extra columns
    aligned_df = aligned_df[
        expected_columns
    ]

    return aligned_df

# ======================================
# PREDICTION SUMMARY
# ======================================


def prediction_summary(
    validation,
    prediction_df
):

    return {

        "rows":
        len(prediction_df),

        "columns":
        prediction_df.shape[1],

        "missing_columns":
        len(
            validation[
                "missing_columns"
            ]
        ),

        "extra_columns":
        len(
            validation[
                "extra_columns"
            ]
        ),

        "is_valid":
        validation[
            "is_valid"
        ]
    }

# ======================================
# GENERATE PREDICTIONS
# ======================================


def predict(
    prediction_df,
    bundle
):

    start_time = time.time()

    # ======================================
    # LOAD OBJECTS
    # ======================================

    model = bundle["model"]

    preprocessor = bundle["preprocessor"]

    selected_features = bundle["selected_features"]

    label_encoder = bundle["label_encoder"]

    task_type = bundle["task_type"]

    # ======================================
    # VALIDATE DATASET
    # ======================================

    validation = validate_prediction_dataset(
        prediction_df,
        bundle
    )

    aligned_df = align_prediction_dataset(
        prediction_df,
        bundle
    )

    # ======================================
    # APPLY PREPROCESSING
    # ======================================

    processed = preprocess_prediction_data(

        df=aligned_df,

        schema=bundle["schema"],

        preprocessor=preprocessor

    )

    processed_df = processed[
        "processed_df"
    ]

    feature_names = processed[
        "feature_names"
    ]

    # ======================================
    # APPLY FEATURE SELECTION
    # ======================================

    processed_df = processed_df.reindex(
        columns=selected_features,
        fill_value=0
    )

    # ======================================
    # PREDICTION
    # ======================================

    predictions = model.predict(
        processed_df
    )

    # ======================================
    # LABEL DECODING
    # ======================================

    if (

        task_type != "Regression"

        and

        label_encoder is not None

    ):

        predictions = (

            label_encoder
            .inverse_transform(
                predictions
            )
        )

    result_df = prediction_df.copy()

    result_df[
        "Prediction"
    ] = predictions

    # ======================================
    # CONFIDENCE SCORE
    # ======================================

    if (

        task_type != "Regression"

        and

        hasattr(
            model,
            "predict_proba"
        )

    ):

        probabilities = (

            model.predict_proba(
                processed_df
            )
        )

        confidence = (

            probabilities.max(
                axis=1
            ) * 100

        )

        result_df[
            "Confidence (%)"
        ] = confidence.round(2)

    runtime = round(

        time.time() - start_time,

        2

    )

    return {

        "prediction_df":
        result_df,

        "runtime":
        runtime,

        "validation":
        validation
    }


# ======================================
# SAVE PREDICTIONS
# ======================================


def save_predictions(

    prediction_df,

    output_path

):

    os.makedirs(

        os.path.dirname(
            output_path
        ),

        exist_ok=True

    )

    prediction_df.to_csv(

        output_path,

        index=False

    )

    return output_path

# ======================================
# PREDICTION REPORT
# ======================================


def prediction_report(

    prediction_results

):

    prediction_df = prediction_results[
        "prediction_df"
    ]

    validation = prediction_results[
        "validation"
    ]

    report = {

        "rows":

        len(prediction_df),

        "columns":

        prediction_df.shape[1],

        "runtime_seconds":

        prediction_results[
            "runtime"
        ],

        "missing_columns":

        validation[
            "missing_columns"
        ],

        "extra_columns":

        validation[
            "extra_columns"
        ],

        "prediction_timestamp":

        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    }

    return report
