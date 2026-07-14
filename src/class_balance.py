import pandas as pd


def analyze_class_balance(target):

    class_counts = (
        target
        .value_counts(dropna=False)
    )

    class_percentages = (
        round(
            target.value_counts(
                normalize=True,
                dropna=False
            ) * 100,
            2
        )
    )

    distribution = pd.DataFrame({

        "Class":
        class_counts.index.astype(str),

        "Count":
        class_counts.values,

        "Percentage":
        class_percentages.values

    })

    majority_pct = (
        class_percentages.max()
    )

    minority_pct = (
        class_percentages.min()
    )

    imbalance_ratio = round(
        majority_pct / max(minority_pct, 0.01),
        2
    )

    if majority_pct >= 90:

        status = "Highly Imbalanced"

        recommendation = (
            "Use F1 Score and class weights."
        )

    elif majority_pct >= 70:

        status = "Moderately Imbalanced"

        recommendation = (
            "Prefer F1 over Accuracy."
        )

    else:

        status = "Balanced"

        recommendation = (
            "Accuracy and F1 are both reliable."
        )

    return {

        "distribution":
        distribution,

        "majority_pct":
        majority_pct,

        "minority_pct":
        minority_pct,

        "imbalance_ratio":
        imbalance_ratio,

        "status":
        status,

        "recommendation":
        recommendation
    }