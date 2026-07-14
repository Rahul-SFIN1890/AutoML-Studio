import pandas as pd
import numpy as np

from sklearn.metrics import (

    # ======================================
    # REGRESSION
    # ======================================

    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    mean_squared_log_error,
    median_absolute_error,
    explained_variance_score,
    max_error,

    # ======================================
    # CLASSIFICATION
    # ======================================

    accuracy_score,
    precision_score,
    recall_score,
    f1_score,

    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    jaccard_score,
    hamming_loss,

    roc_auc_score,
    log_loss,

    confusion_matrix,
    classification_report
)


def evaluate_model(
    model,
    X_test,
    y_test,
    task_type
):

    predictions = model.predict(
        X_test
    )

    # ======================================
    # PREDICTION PROBABILITIES
    # ======================================

    probabilities = None

    if hasattr(
        model,
        "predict_proba"
    ):

        try:

            probabilities = model.predict_proba(
                X_test
            )

        except Exception:

            probabilities = None
    # ======================================
    # REGRESSION
    # ======================================

    if task_type == "Regression":

        r2 = r2_score(
            y_test,
            predictions
        )

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        mse = mean_squared_error(
            y_test,
            predictions
        )

        rmse = mse ** 0.5

        mape = mean_absolute_percentage_error(
            y_test,
            predictions
        )

        median_ae = median_absolute_error(
            y_test,
            predictions
        )

        explained_variance = explained_variance_score(
            y_test,
            predictions
        )

        max_err = max_error(
            y_test,
            predictions
        )

        # ======================================
        # ADJUSTED R2
        # ======================================

        n = len(y_test)

        p = X_test.shape[1]

        if n > p + 1:

            adjusted_r2 = 1 - (

                (1 - r2)

                *

                (n - 1)

            ) / (

                n - p - 1

            )

        else:

            adjusted_r2 = None

        # ======================================
        # RESIDUALS
        # ======================================

        residuals = (
            y_test
            - predictions
        )

        return {

            "task":
            "Regression",

            "metrics": {

                "R2":
                round(r2, 4),

                "Adjusted_R2":
                round(adjusted_r2, 4)
                if adjusted_r2 is not None
                else None,

                "MAE":
                round(mae, 4),

                "MSE":
                round(mse, 4),

                "RMSE":
                round(rmse, 4),

                "MAPE":
                round(mape, 4),

                "Median_AE":
                round(median_ae, 4),

                "Explained_Variance":
                round(explained_variance, 4),

                "Max_Error":
                round(max_err, 4)

            },

            "actual":
            y_test,

            "predictions":
            predictions,

            "residuals":
            residuals

        }

    # ======================================
    # CLASSIFICATION
    # ======================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    cohen_kappa = cohen_kappa_score(
        y_test,
        predictions
    )

    jaccard = jaccard_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    hamming = hamming_loss(
        y_test,
        predictions
    )

    roc_auc = None

    logloss = None

    if probabilities is not None:

        try:

            if probabilities.shape[1] == 2:

                roc_auc = roc_auc_score(

                    y_test,

                    probabilities[:, 1]

                )

            else:

                roc_auc = roc_auc_score(

                    y_test,

                    probabilities,

                    average="weighted",

                    multi_class="ovr"

                )

            logloss = log_loss(

                y_test,

                probabilities

            )

        except Exception:

            pass

    cm = confusion_matrix(

        y_test,

        predictions

    )

    report = classification_report(

        y_test,

        predictions,

        output_dict=True,

        zero_division=0

    )

    return {

        "task":

        "Classification",

        "metrics": {

            "Accuracy":
            round(
                accuracy,
                4
            ),

            "Precision":
            round(
                precision,
                4
            ),

            "Recall":
            round(
                recall,
                4
            ),

            "F1":
            round(
                f1,
                4
            ),

            "Balanced Accuracy":
            round(
                balanced_accuracy,
                4
            ),

            "MCC":
            round(
                mcc,
                4
            ),

            "Cohen Kappa":
            round(
                cohen_kappa,
                4
            ),

            "Jaccard":
            round(
                jaccard,
                4
            ),

            "Hamming Loss":
            round(
                hamming,
                4
            ),

            "ROC AUC":
            (
                round(
                    roc_auc,
                    4
                )
                if roc_auc is not None
                else "N/A"
            ),

            "Log Loss":
            (
                round(
                    logloss,
                    4
                )
                if logloss is not None
                else "N/A"
            )

        },

        "confusion_matrix":

        pd.DataFrame(
            cm
        ),

        "classification_report":

        pd.DataFrame(
            report
        ).T,

        "actual":

        y_test,

        "predictions":

        predictions,

        "probabilities":

        probabilities

    }
