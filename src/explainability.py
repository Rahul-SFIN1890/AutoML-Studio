import pandas as pd


def explain_model(
    model,
    feature_names,
    top_n=20
):

    # ======================================
    # FEATURE IMPORTANCE
    # ======================================

    if hasattr(
        model,
        "feature_importances_"
    ):

        importance = (
            model.feature_importances_
        )

    elif hasattr(
        model,
        "coef_"
    ):

        importance = (
            abs(
                model.coef_
            )
        )

        if len(importance.shape) > 1:

            importance = (
                importance.mean(
                    axis=0
                )
            )

    else:

        return {

            "feature_importance":
            pd.DataFrame(),

            "top_features":
            []
        }

    # ======================================
    # BUILD TABLE
    # ======================================

    importance_df = pd.DataFrame({

        "feature":
        feature_names,

        "importance":
        importance
    })

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    # ======================================
    # TOP FEATURES
    # ======================================

    top_features = (
        importance_df
        .head(top_n)
        ["feature"]
        .tolist()
    )

    return {

        "feature_importance":
        importance_df,

        "top_features":
        top_features
    }