import streamlit as st
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.data_loader import load_dataset
from src.dataset_profiler import profile_dataset
from src.dataset_health import get_dataset_health
from src.target_recommender import recommend_targets
from src.task_detector import detect_task
from src.schema_inference import infer_schema
from src.preprocessor import preprocess_data
from src.eda import perform_eda
from src.class_balance import analyze_class_balance

from src.feature_engineering import (
    engineer_features
)

from src.feature_scaling import (
    select_features
)

from src.model_trainer import (
    train_models
)

from src.evaluator import (
    evaluate_model
)

from src.predictions import (
    save_model_bundle
)

from src.predictions import (

    load_model_bundle,

    predict,

    prediction_summary,

    prediction_report,

    save_predictions,

    validate_prediction_dataset

)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# TITLE
# ==========================================

st.title("🤖 AutoML Studio")

st.markdown(
    """
    Upload a dataset and automatically analyze
    its structure, recommend targets,
    and detect ML problem type.
    """
)

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

# ==========================================
# PROCESS DATASET
# ==========================================

if uploaded_file:

    try:

        # ==========================================
        # LOAD DATASET
        # ==========================================

        dataset_info = load_dataset(uploaded_file)

        df = dataset_info["dataframe"]

        st.success(
            "✅ Dataset Loaded Successfully"
        )

        # ==========================================
        # SCHEMA INFERENCE
        # ==========================================

        schema = infer_schema(df)

        # ==========================================
        # SCHEMA DATAFRAME
        # ==========================================

        schema_df = pd.DataFrame(schema).T

        # ==========================================
        # DATASET HEALTH
        # ==========================================

        health = get_dataset_health(
            df,
            schema
        )

        st.subheader(
            "🏥 Dataset Health Dashboard"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Rows",
                f"{health['rows']:,}"
            )

        with col2:
            st.metric(
                "Columns",
                health["columns"]
            )

        with col3:
            st.metric(
                "Numerical",
                health["numerical_columns"]
            )

        with col4:
            st.metric(
                "Categorical",
                health["categorical_columns"]
            )

        col5, col6, col7, col8 = st.columns(4)

        with col5:
            st.metric(
                "Duplicates",
                health["duplicate_rows"]
            )

        with col6:
            st.metric(
                "Missing Cells",
                health["missing_cells"]
            )

        with col7:
            st.metric(
                "Missing %",
                f"{health['missing_pct']}%"
            )

        with col8:
            st.metric(
                "Memory",
                f"{health['memory_mb']} MB"
            )

        col9, col10 = st.columns(2)

        with col9:
            st.metric(
                "Health Score",
                health["health_score"]
            )

        with col10:
            st.metric(
                "Infinite Values",
                health["infinite_values"]
            )
        # ==========================================
        # HEALTH SCORE
        # ==========================================


        score = health["health_score"]

        st.subheader(
            "📈 Dataset Health Score"
        )

        st.progress(score / 100)

        if score >= 80:

            st.success(
                f"Health Score: {score}/100"
            )

        elif score >= 60:

            st.warning(
                f"Health Score: {score}/100"
            )

        else:

            st.error(
                f"Health Score: {score}/100"
            )

        # ==========================================
        # VALIDATION FINDINGS
        # ==========================================

        st.subheader(
            "🚨 Validation Findings"
        )

        # ------------------------------------------
        # CONSTANT COLUMNS
        # ------------------------------------------

        if health["constant_columns"]:

            st.warning(
                f"⚠️ Constant Columns Detected: "
                f"{len(health['constant_columns'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    {"Column": health["constant_columns"]}
                ),
                width="stretch"
            )

        # ------------------------------------------
        # HIGH MISSING COLUMNS
        # ------------------------------------------

        if health["high_missing_columns"]:

            st.warning(
                f"⚠️ High Missing Columns Detected: "
                f"{len(health['high_missing_columns'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    {
                        "Column":
                        health["high_missing_columns"]
                    }
                ),
                width="stretch"
            )

        # ------------------------------------------
        # HIGH CARDINALITY COLUMNS
        # ------------------------------------------

        if health["high_cardinality_columns"]:

            st.warning(
                f"⚠️ High Cardinality Columns Detected: "
                f"{len(health['high_cardinality_columns'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    {
                        "Column":
                        health["high_cardinality_columns"]
                    }
                ),
                width="stretch"
            )

        # ------------------------------------------
        # POTENTIAL ID COLUMNS
        # ------------------------------------------

        if health["potential_id_columns"]:

            st.info(
                f"ℹ️ Potential ID Columns Detected: "
                f"{len(health['potential_id_columns'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    {
                        "Column":
                        health["potential_id_columns"]
                    }
                ),
                width="stretch"
            )

        # ------------------------------------------
        # EMPTY COLUMNS
        # ------------------------------------------

        if health["empty_columns"]:

            st.error(
                f"❌ Empty Columns Detected: "
                f"{len(health['empty_columns'])}"
            )

            st.dataframe(
                pd.DataFrame(
                    {
                        "Column":
                        health["empty_columns"]
                    }
                ),
                width="stretch"
            )

        # ------------------------------------------
        # INFINITE VALUES
        # ------------------------------------------

        if health["infinite_values"] > 0:

            st.error(
                f"❌ Infinite Values Found: "
                f"{health['infinite_values']}"
            )

        # ------------------------------------------
        # NO ISSUES FOUND
        # ------------------------------------------

        if (
            len(health["constant_columns"]) == 0
            and len(health["high_missing_columns"]) == 0
            and len(health["high_cardinality_columns"]) == 0
            and len(health["potential_id_columns"]) == 0
            and len(health["empty_columns"]) == 0
            and health["infinite_values"] == 0
        ):

            st.success(
                "✅ No major dataset quality issues detected."
            )
        # ==========================================
        # COLUMN PROFILE
        # ==========================================

        profiles = profile_dataset(df)

        profile_df = pd.DataFrame(
            profiles
        ).T

        st.subheader(
            "📊 Profile Summary"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Columns Profiled",
                len(profiles)
            )

        with col2:

            constant_cols = sum(
                p["is_constant"]
                for p in profiles.values()
            )

            st.metric(
                "Constant Columns",
                constant_cols
            )

        with col3:

            cardinality_cols = sum(
                p["is_high_cardinality"]
                for p in profiles.values()
            )

            st.metric(
                "High Cardinality",
                cardinality_cols
            )

        st.dataframe(
            profile_df,
            width="stretch"
        )

        # ==========================================
        # SCHEMA INFERENCE RESULTS
        # ==========================================

        st.subheader(
            "🧠 Schema Inference"
        )

        st.dataframe(
            schema_df,
            width="stretch"
        )

        # ==========================================
        # SEMANTIC TYPE DISTRIBUTION
        # ==========================================

        semantic_counts = (
            schema_df["semantic_type"]
            .value_counts()
        )

        st.subheader(
            "📊 Semantic Type Distribution"
        )

        st.bar_chart(
            semantic_counts
        )

        # ==========================================
        # TARGET RECOMMENDATIONS
        # ==========================================

        recommendations = recommend_targets(
            df,
            profiles,
            schema
        )

        st.subheader(
            "🎯 Target Recommendations"
        )

        recommendation_df = pd.DataFrame(
            recommendations
        )

        st.dataframe(
            recommendation_df.head(10),
            width="stretch"
        )

        # ==========================================
        # TARGET SELECTION
        # ==========================================

        recommended_target = (
            recommendations[0]["column"]
        )

        selected_target = st.selectbox(
            "Select Target Column",
            df.columns,
            index=list(df.columns).index(
                recommended_target
            )
        )

        st.subheader(
            "🎯 Selected Target"
        )

        st.info(
            selected_target
        )

        # ==========================================
        # TASK DETECTION
        # ==========================================

        task_info = detect_task(
            df[selected_target],
            selected_target,
            schema[selected_target][
                "semantic_type"
            ]
        )

        st.subheader(
            "🧠 Task Detection"
        )

        st.success(
                f"Detected Task: {task_info['task']}"
            )    

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Regression Score %",
                f"{task_info['regression_pct']}%"
            )

        with col2:

            st.metric(
                "Classification Score %",
                f"{task_info['classification_pct']}%"
            )

        # ==========================================
        # TASK OVERRIDE
        # ==========================================

        st.subheader(
                "⚙️ Problem Type Selection"
            )

        task_options = [
                "Auto Detect",
                "Regression",
                "Binary Classification",
                "Multiclass Classification"
            ]

        selected_task = st.radio(
                "Choose Problem Type",
                task_options,
                horizontal=True
            )

        # ==========================================
        # FINAL TASK
        # ==========================================

        if selected_task == "Auto Detect":

            final_task = task_info["task"]

        elif selected_task == "Regression":

            final_task = "Regression"

        elif selected_task == "Binary Classification":

            final_task = (
                "Binary Classification"
                )

        else:

            final_task = (
                    "Multiclass Classification"
                )

        st.success(
                f"Final Problem Type: {final_task}"
            )

        if final_task != "Regression":

            balance = analyze_class_balance(
                df[selected_target]
            )

            st.subheader(
                "⚖️ Class Balance Analysis"
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Majority %",
                    f"{balance['majority_pct']}%"
                )

            with col2:

                st.metric(
                    "Minority %",
                    f"{balance['minority_pct']}%"
                )

            with col3:

                st.metric(
                    "Imbalance Ratio",
                    balance["imbalance_ratio"]
                )

            if balance["status"] == "Balanced":

                st.success(balance["status"])

            elif balance["status"] == "Moderately Imbalanced":

                st.warning(balance["status"])

            else:

                st.error(balance["status"])

            st.info(
                balance["recommendation"]
            )

            st.dataframe(
                balance["distribution"],
                width="stretch"
            )

            st.subheader(
                "⚖️ Balancing Strategy"
            )

            if final_task != "Regression":

                if balance["status"] == "Balanced":

                    st.success(
                        "No balancing applied."
                    )

                elif balance["status"] == "Moderately Imbalanced":

                    st.info(
                        "Class Weights will be applied during training."
                    )

                else:

                    st.warning(
                        "SMOTE + Class Weights will be applied during training."
                    )

        # ==========================================
        # TRAINING OPTIONS
        # ==========================================

        st.subheader(
            "⚙️ Training Configuration"
        )

        training_mode = st.selectbox(

            "Training Mode",

            [
                "Fast",
                "Balanced",
                "Best Accuracy"
            ],

            index=1
        )

        if final_task == "Regression":

            optimization_metric = st.selectbox(

                "Optimization Metric",

                [
                    "R2",
                    "RMSE",
                    "MAE"
                ]
            )

        else:

            optimization_metric = st.selectbox(

                "Optimization Metric",

                [
                    "F1",
                    "Accuracy",
                    "Precision",
                    "Recall"
                ]
            )

        # ==========================================
        # START AUTOML
        # ==========================================

        if st.button(
            "🚀 Start AutoML"
        ):

            # ==========================================
            # START TIMER
            # ==========================================

            automl_start = time.time()

            # ==========================================
            # STEP 1 : EDA
            # ==========================================

            with st.spinner(
                "Performing Exploratory Data Analysis..."
            ):

                eda_results = perform_eda(

                    df,

                    selected_target,

                    final_task,

                    schema

                )

            st.success(
                "✅ EDA Completed"
            )

            # ==========================================
            # DATASET INSIGHTS
            # ==========================================

            st.subheader(
                "📊 Dataset Insights"
            )

            # -------------------------------
            # Missing Values
            # -------------------------------

            missing_report = eda_results[
                "missing_report"
            ]

            if not missing_report.empty:

                st.warning(
                    f"{len(missing_report)} columns contain missing values."
                )

                with st.expander(
                    "📋 View Missing Columns"
                ):

                    st.dataframe(
                        missing_report,
                        width="stretch"
                    )

            # -------------------------------
            # Correlated Features
            # -------------------------------

            correlation_report = eda_results[
                "correlation_report"
            ]

            if not correlation_report.empty:

                st.warning(
                    f"{len(correlation_report)} highly correlated feature pairs detected."
                )

                with st.expander(
                    "📋 View Correlated Feature Pairs"
                ):

                    st.dataframe(
                        correlation_report,
                        width="stretch"
                    )

            # -------------------------------
            # Outlier Columns
            # -------------------------------

            outlier_report = eda_results[
                "outlier_report"
            ]

            high_outliers = outlier_report[
                outlier_report[
                    "outlier_pct"
                ] > 5
            ]

            if not high_outliers.empty:

                st.warning(
                    f"{len(high_outliers)} columns contain significant outliers."
                )

                with st.expander(
                    "📋 View Outlier Columns"
                ):

                    st.dataframe(
                        high_outliers,
                        width="stretch"
                    )

            # -------------------------------
            # Skewed Columns
            # -------------------------------

            skew_report = eda_results[
                "skew_report"
            ]

            high_skew = skew_report[
                skew_report[
                    "skew"
                ].abs() > 1
            ]

            if not high_skew.empty:

                st.warning(
                    f"{len(high_skew)} columns are highly skewed."
                )

                with st.expander(
                    "📋 View Highly Skewed Columns"
                ):

                    st.dataframe(
                        high_skew,
                        width="stretch"
                    )

            # -------------------------------
            # Target Insight
            # -------------------------------

            if final_task == "Regression":

                if abs(
                    eda_results[
                        "target_analysis"
                    ]["skew"]
                ) > 1:

                    st.warning(
                        "Target variable is highly skewed."
                    )
            # ==========================================
            # DATASET SUMMARY
            # ==========================================

            st.subheader(
                "📋 Dataset Summary"
            )

            summary = eda_results[
                "dataset_summary"
            ]

            col1, col2, col3, col4 = st.columns(4)

            with col1:

                st.metric(
                    "Rows",
                    summary["rows"]
                )

            with col2:

                st.metric(
                    "Columns",
                    summary["columns"]
                )

            with col3:

                st.metric(
                    "Numeric",
                    summary["numeric_columns"]
                )

            with col4:

                st.metric(
                    "Categorical",
                    summary["categorical_columns"]
                )

            # ==========================================
            # TARGET ANALYSIS
            # ==========================================

            st.subheader(
                "🎯 Target Analysis"
            )

            target_analysis = eda_results[
                "target_analysis"
            ]

            if final_task == "Regression":

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Mean",
                        target_analysis["mean"]
                    )

                    st.metric(
                        "Median",
                        target_analysis["median"]
                    )

                with col2:

                    st.metric(
                        "Std",
                        target_analysis["std"]
                    )

                    st.metric(
                        "Min",
                        target_analysis["min"]
                    )

                with col3:

                    st.metric(
                        "Max",
                        target_analysis["max"]
                    )

                    st.metric(
                        "Skew",
                        target_analysis["skew"]
                    )

            else:

                st.json(
                    target_analysis["classes"]
                )

                st.metric(
                    "Majority Class %",
                    target_analysis[
                        "majority_class_pct"
                    ]
                )

            # ==========================================
            # MISSING VALUE REPORT
            # ==========================================

            st.subheader(
                "🕳 Missing Value Report"
            )

            missing_report = eda_results[
                "missing_report"
            ]

            if missing_report.empty:

                st.success(
                    "No missing values detected."
                )

            else:

                st.dataframe(
                    missing_report,
                    width="stretch"
                )

            # ==========================================
            # FEATURE → TARGET CORRELATION
            # ==========================================

            if final_task == "Regression":

                st.subheader(
                    "🎯 Feature vs Target Correlation"
                )

                correlation_df = eda_results[
                    "target_correlation"
                ]

                if correlation_df.empty:

                    st.info(
                        "Target correlation could not be calculated."
                    )

                else:

                    st.dataframe(
                        correlation_df,
                        width="stretch"
                    )

            st.subheader(
                "🔗 Feature vs Feature Correlation"
            )

            feature_corr = eda_results[
                "correlation_report"
            ]

            if feature_corr.empty:

                st.success(
                    "No highly correlated features detected."
                )

            else:

                st.dataframe(
                    feature_corr,
                    width="stretch"
                )
            # ==========================================
            # STEP 2 : PREPROCESSING
            # ==========================================

            with st.spinner(
                "Preprocessing Dataset..."
            ):

                preprocess_results = preprocess_data(

                    df,

                    selected_target,

                    schema,

                    final_task

                )

            st.success(
                "✅ Preprocessing Completed"
            )

            # ==========================================
            # PREPROCESSING SUMMARY
            # ==========================================

            st.subheader(
                "⚙️ Preprocessing Summary"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(

                    "Original Shape",

                    str(
                        df.shape
                    )

                )

            with col2:

                st.metric(

                    "Processed Shape",

                    str(
                        preprocess_results[
                            "processed_shape"
                        ]
                    )

                )

            # ==========================================
            # DATASET COMPARISON
            # ==========================================

            with st.expander(
                "Compare Datasets"
            ):

                left, right = st.columns(2)

                with left:

                    st.write(
                        "Original Dataset"
                    )

                    st.dataframe(
                        df.head()
                    )

                with right:

                    st.write(
                        "Processed Dataset"
                    )

                    st.dataframe(

                        preprocess_results[
                            "processed_df"
                        ].head()

                    )

                # ==========================================
                # TARGET QUALITY
                # ==========================================

                quality = preprocess_results["target_quality"]

                st.subheader(
                    "🎯 Target Quality"
                )

                col1, col2, col3, col4 = st.columns(4)

                with col1:

                    st.metric(
                        "Original Rows",
                        quality["original_rows"]
                    )

                with col2:

                    st.metric(
                        "Training Rows",
                        quality["training_rows"]
                    )

                with col3:

                    st.metric(
                        "Rows Removed",
                        quality["removed_rows"]
                    )

                with col4:

                    st.metric(
                        "Missing Target %",
                        f"{quality['missing_target_pct']}%"
                    )

                # ==========================================
                # FEATURE ENGINEERING
                # ==========================================

                with st.spinner(
                    "Engineering Features..."
                ):

                    feature_engineering_results = engineer_features(

                        preprocess_results[
                            "processed_df"
                        ],

                        schema,

                        eda_results

                    )

                st.success(
                    "✅ Feature Engineering Completed"
                )

                st.subheader(
                    "🛠 Feature Engineering Summary"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(

                        "Created Features",

                        len(
                            feature_engineering_results[
                                "created_features"
                            ]
                        )

                    )

                with col2:

                    st.metric(

                        "Dropped Features",

                        len(
                            feature_engineering_results[
                                "dropped_features"
                            ]
                        )

                    )

                st.dataframe(

                    feature_engineering_results[
                        "engineered_df"
                    ].head(),

                    width="stretch"

                )

                if quality["missing_target_pct"] < 5:

                    st.success(
                        "✅ Less than 5% of target values were missing. Training quality is unlikely to be affected."
                    )

                elif quality["missing_target_pct"] <= 20:

                    st.warning(
                        "⚠ Between 5% and 20% of target values were missing. Model performance may be affected."
                    )

                else:

                    st.error(
                        "❌ More than 20% of target values were missing. Consider collecting more target labels before training."
                    )

                # ==========================================
                # FEATURE SELECTION
                # ==========================================

                with st.spinner(
                    "Selecting Best Features..."
                ):

                    feature_selection_results = select_features(

                        feature_engineering_results[
                            "engineered_df"
                        ],

                        preprocess_results[
                            "y"
                        ],

                        final_task

                    )

                st.success(
                    "✅ Feature Selection Completed"
                )

                st.subheader(
                    "🎯 Feature Selection"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(

                        "Selected Features",

                        len(
                            feature_selection_results[
                                "selected_features"
                            ]
                        )

                    )

                with col2:

                    st.metric(

                        "Removed Features",

                        len(
                            feature_selection_results[
                                "removed_features"
                            ]
                        )

                    )

                st.dataframe(

                    feature_selection_results[
                        "feature_scores"
                    ],

                    width="stretch"

                )
                print("=" * 80)
                print("APP DEBUG")

                print("Feature Selection Shape")
                print(feature_selection_results["selected_df"].shape)

                print("Target Shape")
                print(preprocess_results["y"].shape)

                print("Feature Index")
                print(feature_selection_results["selected_df"].index[:10])

                print("Target Index")
                print(preprocess_results["y"].index[:10])

                print("NaN in Target")
                print(preprocess_results["y"].isna().sum())

                print("=" * 80)
                # ==========================================
                # MODEL TRAINING
                # ==========================================

                with st.spinner(
                    "Training Models..."
                ):

                    training_results = train_models(

                        X=feature_selection_results[
                            "selected_df"
                        ],

                        y=preprocess_results[
                            "y"
                        ],

                        task_type=final_task,

                        preprocess_results=preprocess_results,

                        feature_engineering_results=feature_engineering_results,

                        feature_selection_results=feature_selection_results,

                        schema=schema,

                        target_column=selected_target,

                        optimization_metric=optimization_metric,

                        training_mode=training_mode,

                        class_balance=(

                            balance["status"]

                            if final_task != "Regression"

                            else None

                        )

                    )

                st.success(
                    "✅ Model Training Completed"
                )

                # ==========================================
                # MODEL LEADERBOARD
                # ==========================================

                st.subheader(
                    "🏆 Model Leaderboard"
                )

                st.dataframe(

                    training_results[
                        "leaderboard"
                    ],

                    width="stretch"

                )

                # ==========================================
                # BEST MODEL
                # ==========================================

                st.success(

                    f"🥇 Best Model: "

                    f"{training_results['best_model_name']}"

                )

                # ==========================================
                # MODEL EVALUATION
                # ==========================================

                evaluation = training_results[
                    "best_model_evaluation"
                ]

                metrics = evaluation[
                    "metrics"
                ]

                st.divider()

                st.header(
                    "📊 Model Evaluation"
                )

                if final_task == "Regression":

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "R² Score",
                            metrics["R2"]
                        )

                        st.metric(
                            "MAE",
                            metrics["MAE"]
                        )

                        st.metric(
                            "RMSE",
                            metrics["RMSE"]
                        )

                    with col2:

                        st.metric(
                            "MSE",
                            metrics["MSE"]
                        )

                        st.metric(
                            "MAPE",
                            f"{metrics['MAPE']} %"
                        )

                        st.metric(
                            "Median AE",
                            metrics["Median_AE"]
                        )

                    with col3:

                        st.metric(
                            "Explained Variance",
                            metrics["Explained_Variance"]
                        )

                        st.metric(
                            "Max Error",
                            metrics["Max_Error"]
                        )

                        st.metric(
                            "Adjusted R²",
                            metrics["Adjusted_R2"]
                        )

                    # ======================================
                    # ACTUAL VS PREDICTED
                    # ======================================

                    st.subheader(
                            "📈 Actual vs Predicted"
                    )

                    comparison_df = pd.DataFrame({

                            "Actual":
                            evaluation["actual"],

                            "Predicted":
                            evaluation["predictions"]

                    })

                    st.dataframe(
                            comparison_df.head(20),
                            width="stretch"
                    )
                    
                    # ======================================
                    # PREDICTION SUMMARY
                    # ======================================

                    st.subheader(
                        "📊 Prediction Summary"
                    )

                    actual = evaluation["actual"]

                    predicted = evaluation["predictions"]

                    residuals = evaluation["residuals"]

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Total Predictions",
                            len(actual)
                        )

                    with col2:

                        st.metric(
                            "Average Actual",
                            round(actual.mean(), 2)
                        )

                    with col3:

                        st.metric(
                            "Average Predicted",
                            round(predicted.mean(), 2)
                        )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Mean Residual",
                            round(residuals.mean(), 2)
                        )

                    with col2:

                        st.metric(
                            "Maximum Residual",
                            round(abs(residuals).max(), 2)
                        )

                    with col3:

                        st.metric(
                            "Residual Std Dev",
                            round(residuals.std(), 2)
                        )

                    # ======================================
                    # PREDICTION QUALITY
                    # ======================================

                    st.subheader(
                        "🎯 Prediction Quality"
                    )

                    percentage_error = (

                        abs(actual - predicted)

                        /

                        abs(actual)

                    ).replace(
                        [float("inf")],
                        0
                    ).fillna(0)

                    within_5 = (
                        percentage_error <= 0.05
                    ).sum()

                    within_10 = (
                        percentage_error <= 0.10
                    ).sum()

                    within_20 = (
                        percentage_error <= 0.20
                    ).sum()

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Within 5%",
                            within_5
                        )

                    with col2:

                        st.metric(
                            "Within 10%",
                            within_10
                        )

                    with col3:

                        st.metric(
                            "Within 20%",
                            within_20
                        )

                    # ======================================
                    # RESIDUAL SAMPLE
                    # ======================================

                    st.subheader(
                            "📉 Residual Sample"
                        )

                    residual_df = pd.DataFrame({

                            "Actual":
                            evaluation["actual"],

                            "Predicted":
                            evaluation["predictions"],

                            "Residual":
                            evaluation["residuals"]

                    })

                    st.dataframe(
                            residual_df.head(20),
                            width="stretch"
                    )

                    # ======================================
                    # RESIDUAL STATISTICS
                    # ======================================

                    st.subheader(
                            "📋 Residual Statistics"
                        )

                    residuals = evaluation["residuals"]

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Mean Residual",
                            round(residuals.mean(), 4)
                        )

                    with col2:

                        st.metric(
                                "Residual Std",
                                round(residuals.std(), 4)
                        )

                    with col3:

                        st.metric(
                                "Max Residual",
                                round(abs(residuals).max(), 4)
                        )

                    # ======================================
                    # ACTUAL VS PREDICTED SCATTER PLOT
                    # ======================================

                    st.success("✅ Plot reached")

                    st.subheader(
                        "📈 Actual vs Predicted Scatter Plot"
                    )

                    fig, ax = plt.subplots(
                        figsize=(5, 4)
                    )

                    ax.scatter(
                        evaluation["actual"],
                        evaluation["predictions"],
                        alpha=0.6
                    )

                    # Ideal prediction line

                    min_val = min(
                        evaluation["actual"].min(),
                        evaluation["predictions"].min()
                    )

                    max_val = max(
                        evaluation["actual"].max(),
                        evaluation["predictions"].max()
                    )

                    ax.plot(
                        [min_val, max_val],
                        [min_val, max_val],
                        linestyle="--"
                    )

                    ax.set_xlabel(
                        "Actual Values"
                    )

                    ax.set_ylabel(
                        "Predicted Values"
                    )

                    ax.set_title(
                        "Actual vs Predicted"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # ======================================
                    # RESIDUAL PLOT
                    # ======================================

                    st.subheader(
                        "📉 Residual Plot"
                    )

                    fig, ax = plt.subplots(
                        figsize=(5, 4)
                    )

                    ax.scatter(

                        evaluation["predictions"],

                        evaluation["residuals"],

                        alpha=0.6

                    )

                    ax.axhline(

                        y=0,

                        linestyle="--"

                    )

                    ax.set_xlabel(
                        "Predicted Values"
                    )

                    ax.set_ylabel(
                        "Residuals"
                    )

                    ax.set_title(
                        "Residual Plot"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # ======================================
                    # RESIDUAL DISTRIBUTION
                    # ======================================

                    st.subheader(
                        "📊 Residual Distribution"
                    )

                    fig, ax = plt.subplots(
                        figsize=(5, 4)
                    )

                    ax.hist(
                        evaluation["residuals"],
                        bins=30,
                        edgecolor="black"
                    )

                    ax.axvline(
                        x=0,
                        linestyle="--"
                    )

                    ax.set_xlabel(
                        "Residual"
                    )

                    ax.set_ylabel(
                        "Frequency"
                    )

                    ax.set_title(
                        "Residual Distribution"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                else:

                    # ======================================
                    # CLASSIFICATION METRICS
                    # ======================================

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Accuracy",
                            metrics["Accuracy"]
                        )

                        st.metric(
                            "Precision",
                            metrics["Precision"]
                        )

                        st.metric(
                            "Recall",
                            metrics["Recall"]
                        )

                    with col2:

                        st.metric(
                            "F1 Score",
                            metrics["F1"]
                        )

                        st.metric(
                            "ROC AUC",
                            metrics["ROC AUC"]
                        )

                        st.metric(
                            "Balanced Accuracy",
                            metrics["Balanced Accuracy"]
                        )

                    with col3:

                        st.metric(
                            "Log Loss",
                            metrics["Log Loss"]
                        )

                        st.metric(
                            "Matthews CC",
                            metrics["MCC"]
                        )

                        st.metric(
                            "Cohen Kappa",
                            metrics["Cohen Kappa"]
                        )

                        st.metric(
                            "Jaccard",
                            metrics["Jaccard"]
                        )

                        st.metric(
                            "Hamming Loss",
                            metrics["Hamming Loss"]
                        )

                    # ======================================
                    # CONFUSION MATRIX
                    # ======================================

                    st.subheader(
                        "📊 Confusion Matrix"
                    )

                    st.dataframe(
                        evaluation["confusion_matrix"],
                        width="stretch"
                    )

                    # ======================================
                    # CLASSIFICATION REPORT
                    # ======================================

                    st.subheader(
                        "📋 Classification Report"
                    )

                    st.dataframe(
                        evaluation["classification_report"],
                        width="stretch"
                    )

                    # ======================================
                    # CONFUSION MATRIX
                    # ======================================

                    st.subheader(
                        "📊 Confusion Matrix"
                    )

                    fig, ax = plt.subplots(
                        figsize=(5, 4)
                    )

                    sns.heatmap(

                        evaluation["confusion_matrix"],

                        annot=True,

                        fmt="d",

                        cmap="Blues",

                        ax=ax

                    )

                    ax.set_xlabel(
                        "Predicted"
                    )

                    ax.set_ylabel(
                        "Actual"
                    )

                    ax.set_title(
                        "Confusion Matrix"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                    # ======================================
                    # ROC CURVE
                    # ======================================

                    if evaluation["probabilities"] is not None:

                        try:

                            from sklearn.metrics import (
                                RocCurveDisplay
                            )

                            probabilities = evaluation[
                                "probabilities"
                            ]

                            if probabilities.shape[1] == 2:

                                st.subheader(
                                    "📈 ROC Curve"
                                )

                                fig, ax = plt.subplots(
                                    figsize=(5, 4)
                                )

                                RocCurveDisplay.from_predictions(

                                    evaluation["actual"],

                                    probabilities[:, 1],

                                    ax=ax

                                )

                                st.pyplot(fig)
                                plt.close(fig)

                            else:

                                st.info(
                                    "ROC Curve is available only for Binary Classification."
                                )

                        except Exception as e:

                            st.warning(
                                f"ROC Curve could not be generated: {e}"
                            )
                    # ======================================
                    # PRECISION RECALL CURVE
                    # ======================================

                    if evaluation["probabilities"] is not None:

                        try:

                            from sklearn.metrics import (
                                PrecisionRecallDisplay
                            )

                            probabilities = evaluation[
                                "probabilities"
                            ]

                            if probabilities.shape[1] == 2:

                                st.subheader(
                                    "📈 Precision-Recall Curve"
                                )

                                fig, ax = plt.subplots(
                                    figsize=(5, 4)
                                )

                                PrecisionRecallDisplay.from_predictions(

                                    evaluation["actual"],

                                    probabilities[:, 1],

                                    ax=ax

                                )

                                st.pyplot(fig)

                                plt.close(fig)

                            else:

                                st.info(
                                    "Precision-Recall Curve is available only for Binary Classification."
                                )

                        except Exception as e:

                            st.warning(
                                f"Precision-Recall Curve could not be generated: {e}"
                            )

                    # ======================================
                    # ACTUAL VS PREDICTED
                    # ======================================

                    st.subheader(
                        "🎯 Actual vs Predicted"
                    )

                    comparison_df = pd.DataFrame({

                        "Actual":
                        evaluation["actual"],

                        "Predicted":
                        evaluation["predictions"]

                    })

                    st.dataframe(
                        comparison_df.head(20),
                        width="stretch"
                    )
                    # ======================================
                    # PREDICTION SUMMARY
                    # ======================================

                    st.subheader(
                        "📊 Prediction Summary"
                    )

                    correct_predictions = (

                        comparison_df["Actual"]

                        ==

                        comparison_df["Predicted"]

                    ).sum()

                    incorrect_predictions = (

                        comparison_df["Actual"]

                        !=

                        comparison_df["Predicted"]

                    ).sum()

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(

                            "Correct Predictions",

                            correct_predictions

                        )

                    with col2:

                        st.metric(

                            "Incorrect Predictions",

                            incorrect_predictions

                        )
        # ==========================================
        # REASONS
        # ==========================================

        st.subheader(
            "💡 Why this decision?"
        )

        for reason in task_info["reasons"]:

            st.success(reason)

        # ==========================================
        # PREDICT ON NEW DATASET
        # ==========================================

        st.divider()

        st.header(
            "🔮 Predict on New Dataset"
        )

        prediction_file = st.file_uploader(

            "Upload CSV for Prediction",

            type=["csv"],

            key="prediction_file"

        )

        if prediction_file is not None:

            if not os.path.exists("models/best_model.pkl"):

                st.error(
                    "Please train a model first."
                )

            else:

                bundle = load_model_bundle(
                    "models/best_model.pkl"
                )

                st.success(
                    "✅ Saved Model Loaded Successfully"
                )

                # ======================================
                # MODEL INFORMATION
                # ======================================

                training_info = bundle[
                    "training_info"
                ]

                st.subheader(
                    "🤖 Loaded Model Information"
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Task",
                        bundle["task_type"]
                    )

                    st.metric(
                        "Target",
                        bundle["target_column"]
                    )

                with col2:

                    st.metric(
                        "Training Rows",
                        training_info["rows"]
                    )

                    st.metric(
                        "Training Columns",
                        training_info["columns"]
                    )

                with col3:

                    st.metric(
                        "Optimization Metric",
                        bundle["optimization_metric"]
                    )

                    st.metric(
                        "Model Created",
                        training_info["timestamp"]
                    )

                prediction_df = pd.read_csv(
                    prediction_file
                )

                validation = validate_prediction_dataset(

                    prediction_df,

                    bundle

                )

                st.subheader(
                    "Prediction Dataset Preview"
                )

                st.dataframe(
                    prediction_df.head(),
                    width="stretch"
                )

                st.subheader(
                    "📋 Dataset Validation"
                )

                if validation["is_valid"]:

                    st.success(
                        "✅ Uploaded dataset matches the training schema."
                    )

                else:

                    st.error(
                        "❌ Uploaded dataset does not match the training schema."
                    )

                if validation["missing_columns"]:

                    st.warning(
                        f"Missing Columns: {validation['missing_columns']}"
                    )

                if validation["extra_columns"]:

                    st.info(
                        f"Extra Columns: {validation['extra_columns']}"
                    )

                if st.button(
                    "🚀 Generate Predictions"
                ):

                    with st.spinner(
                        "Generating Predictions..."
                    ):

                        prediction_results = predict(

                            prediction_df,

                            bundle

                        )

                    st.success(
                        "✅ Predictions Generated Successfully"
                    )

                    prediction_output = prediction_results[
                        "prediction_df"
                    ]

                    # ======================================
                    # PREDICTION SUMMARY
                    # ======================================

                    summary = prediction_summary(

                        prediction_results[
                            "validation"
                        ],

                        prediction_output

                    )

                    st.subheader(
                        "📊 Prediction Summary"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Rows",
                            summary["rows"]
                        )

                    with col2:

                        st.metric(
                            "Columns",
                            summary["columns"]
                        )

                    with col3:

                        st.metric(
                            "Runtime (sec)",
                            prediction_results["runtime"]
                        )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(
                            "Missing Columns",
                            summary["missing_columns"]
                        )

                    with col2:

                        st.metric(
                            "Extra Columns",
                            summary["extra_columns"]
                        )

                    # ======================================
                    # PREVIEW
                    # ======================================

                    st.subheader(
                        "📄 Prediction Preview"
                    )

                    st.dataframe(

                        prediction_output,

                        width="stretch"

                    )

                    # ======================================
                    # SAVE PREDICTIONS
                    # ======================================

                    output_path = save_predictions(

                        prediction_output,

                        "predictions/predictions.csv"

                    )

                    with open(

                        output_path,

                        "rb"

                    ) as file:

                        st.download_button(

                            "⬇ Download Predictions",

                            file,

                            file_name="predictions.csv",

                            mime="text/csv"

                        )
        # ==========================================
        # DETAILS
        # ==========================================

        with st.expander(
            "📊 View Detection Details"
        ):

            st.write(
                f"Unique Values: "
                f"{task_info['unique_count']}"
            )

            st.write(
                f"Unique Ratio: "
                f"{task_info['unique_ratio']}"
            )

            st.write(
                f"Regression Raw Score: "
                f"{task_info['regression_score']}"
            )

            st.write(
                f"Classification Raw Score: "
                f"{task_info['classification_score']}"
            )

    except Exception as e:

        st.error(
            f"Error: {str(e)}"
        )
