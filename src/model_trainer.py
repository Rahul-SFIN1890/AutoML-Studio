import time
import traceback

import pandas as pd

from sklearn.model_selection import (
    train_test_split
)

from imblearn.over_sampling import (
    SMOTE
)

# ======================================
# EVALUATOR
# ======================================

from src.evaluator import (
    evaluate_model
)

# ======================================
# MODEL PERSISTENCE
# ======================================

from src.predictions import (
    save_model_bundle
)

# ======================================
# REGRESSION MODELS
# ======================================

from sklearn.linear_model import (
    LinearRegression
)

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from xgboost import (
    XGBRegressor
)

# ======================================
# CLASSIFICATION MODELS
# ======================================

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from xgboost import (
    XGBClassifier
)


def train_models(

    X,
    y,
    task_type,

    preprocess_results,

    feature_engineering_results,

    feature_selection_results,

    schema,

    target_column,

    selected_models=None,

    optimization_metric=None,

    training_mode="Balanced",

    test_size=0.2,

    class_balance=None,

    random_state=42

):

    # ======================================
    # DATASET SAMPLING
    # ======================================

    original_rows = len(X)

    MAX_ROWS = 100000

    if len(X) > MAX_ROWS:

        sampled_idx = X.sample(
            n=MAX_ROWS,
            random_state=random_state
        ).index

        X = X.loc[sampled_idx]
        y = y.loc[sampled_idx]

    training_rows = len(X)

    # ======================================
    # BALANCING STRATEGY
    # ======================================

    use_class_weight = False

    use_smote = False

    if task_type != "Regression":

        if class_balance == "Moderately Imbalanced":

            use_class_weight = True

        elif class_balance == "Highly Imbalanced":

            use_class_weight = True
            use_smote = True

    # ======================================
    # TRAINING MODE
    # ======================================

    if training_mode == "Fast":

        rf_estimators = 100
        xgb_estimators = 100

    elif training_mode == "Balanced":

        rf_estimators = 200
        xgb_estimators = 300

    else:

        rf_estimators = 500
        xgb_estimators = 500

    # ======================================
    # TRAIN TEST SPLIT
    # ======================================

    stratify = None

    if task_type != "Regression":

        stratify = y

    print("=" * 80)
    print("TRAINER BEFORE SPLIT")

    print("X shape :", X.shape)
    print("y shape :", y.shape)

    print("X index")
    print(X.index[:10])

    print("y index")
    print(y.index[:10])

    print("NaN in y :", y.isna().sum())

    print(y.head(10))

    print("=" * 80)

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify

    )

    print("=" * 80)
    print("TRAINER AFTER SPLIT")

    print("Train X :", X_train.shape)
    print("Train y :", y_train.shape)

    print("Test X :", X_test.shape)
    print("Test y :", y_test.shape)

    print("Train NaN :", y_train.isna().sum())
    print("Test NaN :", y_test.isna().sum())

    print("=" * 80)

    # ======================================
    # APPLY SMOTE
    # ======================================

    if use_smote:

        smote = SMOTE(
            random_state=random_state
        )

        X_train, y_train = smote.fit_resample(

            X_train,
            y_train

        )

    # ======================================
    # ADAPTIVE MODEL SELECTION
    # ======================================

    if training_rows < 50000:

        size_mode = "small"

    elif training_rows < 200000:

        size_mode = "medium"

    else:

        size_mode = "large"

    # ======================================
    # REGRESSION MODELS
    # ======================================

    if task_type == "Regression":

        if size_mode == "small":

            models = {

                "Linear Regression":
                LinearRegression(),

                "Random Forest":
                RandomForestRegressor(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                ),

                "Extra Trees":
                ExtraTreesRegressor(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                ),

                "Gradient Boosting":
                GradientBoostingRegressor(

                    random_state=random_state

                ),

                "XGBoost":
                XGBRegressor(

                    n_estimators=xgb_estimators,
                    learning_rate=0.05,
                    random_state=random_state,
                    n_jobs=-1

                )

            }

        elif size_mode == "medium":

            models = {

                "Linear Regression":
                LinearRegression(),

                "Random Forest":
                RandomForestRegressor(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                ),

                "XGBoost":
                XGBRegressor(

                    n_estimators=xgb_estimators,
                    learning_rate=0.05,
                    random_state=random_state,
                    n_jobs=-1

                )

            }

        else:

            models = {

                "Linear Regression":
                LinearRegression(),

                "Random Forest":
                RandomForestRegressor(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                )

            }

    # ======================================
    # CLASSIFICATION MODELS
    # ======================================

    else:

        if size_mode == "small":

            models = {

                "Logistic Regression":
                LogisticRegression(

                    max_iter=1000,

                    class_weight=(

                        "balanced"

                        if use_class_weight

                        else None

                    )

                ),

                "Random Forest":
                RandomForestClassifier(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state,

                    class_weight=(

                        "balanced"

                        if use_class_weight

                        else None

                    )

                ),

                "Extra Trees":
                ExtraTreesClassifier(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state,

                    class_weight=(

                        "balanced"

                        if use_class_weight

                        else None

                    )

                ),

                "Gradient Boosting":
                GradientBoostingClassifier(

                    random_state=random_state

                ),

                "XGBoost":
                XGBClassifier(

                    n_estimators=xgb_estimators,
                    learning_rate=0.05,
                    random_state=random_state,
                    eval_metric="logloss",
                    n_jobs=-1

                )

            }

        elif size_mode == "medium":

            models = {

                "Logistic Regression":
                LogisticRegression(

                    max_iter=1000

                ),

                "Random Forest":
                RandomForestClassifier(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                ),

                "XGBoost":
                XGBClassifier(

                    n_estimators=xgb_estimators,
                    learning_rate=0.05,
                    random_state=random_state,
                    eval_metric="logloss",
                    n_jobs=-1

                )

            }

        else:

            models = {

                "Logistic Regression":
                LogisticRegression(

                    max_iter=1000

                ),

                "Random Forest":
                RandomForestClassifier(

                    n_estimators=rf_estimators,
                    n_jobs=-1,
                    random_state=random_state

                )

            }

    # ======================================
    # USER MODEL SELECTION
    # ======================================

    if selected_models:

        models = {

            model_name: model

            for model_name, model

            in models.items()

            if model_name in selected_models

        }

        if len(models) == 0:

            raise ValueError(

                "No models selected."

            )
    # ======================================
    # TRAIN MODELS
    # ======================================

    leaderboard = []

    trained_models = {}

    evaluations = {}

    for model_name, model in models.items():

        try:

            start_time = time.time()

            print("=" * 80)
            print(f"Training {model_name}")

            print("NaN in X_train :", X_train.isna().sum().sum())
            print("NaN in y_train :", y_train.isna().sum())

            print("X_train Shape :", X_train.shape)
            print("y_train Shape :", y_train.shape)

            print("=" * 80)

            # ======================================
            # TRAIN MODEL
            # ======================================

            model.fit(

                X_train,
                y_train

            )

            runtime = round(

                time.time() - start_time,
                2

            )

            # ======================================
            # EVALUATE MODEL
            # ======================================

            evaluation = evaluate_model(

                model=model,
                X_test=X_test,
                y_test=y_test,
                task_type=task_type

            )

            evaluations[
                model_name
            ] = evaluation

            metrics = evaluation["metrics"]

            leaderboard_row = {

                "model":
                model_name,

                "runtime_sec":
                runtime

            }

            leaderboard_row.update(
                metrics
            )

            leaderboard.append(
                leaderboard_row
            )

            trained_models[
                model_name
            ] = model

            print(f"✅ {model_name} Finished")

        except Exception:

            print("=" * 80)
            print(f"{model_name} FAILED")
            traceback.print_exc()
            print("=" * 80)
        # ======================================
    # LEADERBOARD
    # ======================================

    leaderboard_df = pd.DataFrame(
        leaderboard
    )

    if leaderboard_df.empty:

        raise ValueError(
            "No models trained successfully."
        )

    # ======================================
    # SORT LEADERBOARD
    # ======================================

    if task_type == "Regression":

        metric = (
            optimization_metric
            or "R2"
        )

        ascending = metric in [
            "MAE",
            "MSE",
            "RMSE",
            "MAPE",
            "Median_AE",
            "Max_Error"
        ]

        leaderboard_df = (
            leaderboard_df
            .sort_values(
                metric,
                ascending=ascending
            )
            .reset_index(
                drop=True
            )
        )

    else:

        metric = (
            optimization_metric
            or "F1"
        )

        leaderboard_df = (
            leaderboard_df
            .sort_values(
                metric,
                ascending=False
            )
            .reset_index(
                drop=True
            )
        )

    # ======================================
    # BEST MODEL
    # ======================================

    best_model_name = (
        leaderboard_df.iloc[0]["model"]
    )

    best_model = trained_models[
        best_model_name
    ]

    best_model_evaluation = evaluations[
        best_model_name
    ]

    print("=" * 80)
    print("BEST MODEL")
    print(best_model_name)
    print(best_model_evaluation["metrics"])
    print("=" * 80)

    # ======================================
    # SAVE MODEL BUNDLE
    # ======================================

    model_path = save_model_bundle(

        model=best_model,

        preprocess_results=preprocess_results,

        feature_engineering_results=feature_engineering_results,

        feature_selection_results=feature_selection_results,

        schema=schema,

        target_column=target_column,

        task_type=task_type,

        optimization_metric=optimization_metric,

        training_rows=training_rows,

        training_columns=X.shape[1],

        save_path="models/best_model.pkl"

    )

    print("=" * 80)
    print("MODEL SAVED")
    print(model_path)
    print("=" * 80)

    # ======================================
    # RETURN
    # ======================================

    return {

        # ======================================
        # LEADERBOARD
        # ======================================

        "leaderboard":
        leaderboard_df,

        # ======================================
        # BEST MODEL
        # ======================================

        "best_model":
        best_model,

        "best_model_name":
        best_model_name,

        "best_model_evaluation":
        best_model_evaluation,

        # ======================================
        # ALL MODELS
        # ======================================

        "trained_models":
        trained_models,

        "evaluations":
        evaluations,

        "models_trained":
        list(
            trained_models.keys()
        ),

        # ======================================
        # METRICS
        # ======================================

        "metrics":
        best_model_evaluation[
            "metrics"
        ],

        "model_path":
        model_path,

        # ======================================
        # PREDICTIONS
        # ======================================

        "predictions":
        best_model_evaluation[
            "predictions"
        ],

        "actual":
        best_model_evaluation[
            "actual"
        ],

        # ======================================
        # REGRESSION ONLY
        # ======================================

        "residuals":
        best_model_evaluation.get(
            "residuals"
        ),

        # ======================================
        # CLASSIFICATION ONLY
        # ======================================

        "probabilities":
        best_model_evaluation.get(
            "probabilities"
        ),

        "confusion_matrix":
        best_model_evaluation.get(
            "confusion_matrix"
        ),

        "classification_report":
        best_model_evaluation.get(
            "classification_report"
        ),

        # ======================================
        # TEST DATA
        # ======================================

        "X_test":
        X_test,

        "y_test":
        y_test,

        # ======================================
        # TRAIN / TEST SPLITS
        # ======================================

        "X_train":
        X_train,

        "y_train":
        y_train,

        # ======================================
        # DATASET INFORMATION
        # ======================================

        "original_rows":
        original_rows,

        "training_rows":
        training_rows,

        "dataset_mode":
        size_mode,

        # ======================================
        # TRAINING SETTINGS
        # ======================================

        "optimization_metric":
        optimization_metric,

        "training_mode":
        training_mode,

        "task_type":
        task_type
    }
