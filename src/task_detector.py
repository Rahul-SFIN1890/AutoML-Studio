import pandas as pd

# ==========================================
# KEYWORDS
# ==========================================

CLASSIFICATION_KEYWORDS = [
    "target",
    "label",
    "class",
    "churn",
    "default",
    "fraud",
    "status",
    "outcome",
    "approved",
    "rejected"
]

REGRESSION_KEYWORDS = [
    "price",
    "salary",
    "income",
    "sales",
    "profit",
    "revenue",
    "amount",
    "cost",
    "score"
]


# ==========================================
# TASK DETECTOR
# ==========================================

def detect_task(
    target_series,
    target_name,
    semantic_type
):

    regression_score = 0
    classification_score = 0

    reasons = []

    target_name = target_name.lower()

    unique_count = target_series.nunique()

    total_rows = len(target_series)

    unique_ratio = (
        unique_count /
        max(total_rows, 1)
    )

    # ==========================================
    # COLUMN NAME SIGNALS
    # ==========================================

    for keyword in REGRESSION_KEYWORDS:

        if keyword in target_name:

            regression_score += 30

            reasons.append(
                f"Target name contains '{keyword}'"
            )

    for keyword in CLASSIFICATION_KEYWORDS:

        if keyword in target_name:

            classification_score += 30

            reasons.append(
                f"Target name contains '{keyword}'"
            )

    # ==========================================
    # SEMANTIC TYPE SIGNALS
    # ==========================================

    if semantic_type == "numeric":

        regression_score += 30

        reasons.append(
            "Semantic type is numeric"
        )

    elif semantic_type == "categorical":

        classification_score += 40

        reasons.append(
            "Semantic type is categorical"
        )

    elif semantic_type == "text":

        classification_score += 20

        reasons.append(
            "Semantic type is text"
        )

    elif semantic_type == "datetime":

        classification_score -= 20

        reasons.append(
            "Datetime column detected"
        )

    elif semantic_type == "identifier":

        classification_score -= 50
        regression_score -= 50

        reasons.append(
            "Identifier column detected"
        )

    # ==========================================
    # BINARY CHECK
    # ==========================================

    unique_values = set(
        target_series
        .dropna()
        .unique()
    )

    if unique_values.issubset({0, 1}):

        classification_score += 60

        reasons.append(
            "Binary target detected"
        )

    # ==========================================
    # LOW CARDINALITY NUMERIC
    # ==========================================

    if (
        semantic_type == "numeric"
        and unique_count <= 15
    ):

        classification_score += 30

        reasons.append(
            "Numeric target with low cardinality"
        )

    # ==========================================
    # CARDINALITY CHECK
    # ==========================================

    if unique_count <= 10:

        classification_score += 20

        reasons.append(
            f"Only {unique_count} unique values"
        )

    elif unique_ratio > 0.05:

        regression_score += 30

        reasons.append(
            f"High cardinality ({unique_count} values)"
        )

    # ==========================================
    # NORMALIZED PERCENTAGES
    # ==========================================

    total_score = (
        regression_score
        + classification_score
    )

    if total_score == 0:

        regression_pct = 0
        classification_pct = 0

    else:

        regression_pct = round(
            regression_score
            / total_score
            * 100,
            2
        )

        classification_pct = round(
            classification_score
            / total_score
            * 100,
            2
        )

    # ==========================================
    # FINAL TASK
    # ==========================================

    if regression_score >= classification_score:

        task = "Regression"

    else:

        if unique_count == 2:

            task = (
                "Binary Classification"
            )

        else:

            task = (
                "Multiclass Classification"
            )

    # ==========================================
    # RETURN
    # ==========================================

    return {

        "task": task,

        "regression_score":
        regression_score,

        "classification_score":
        classification_score,

        "regression_pct":
        regression_pct,

        "classification_pct":
        classification_pct,

        "unique_count":
        unique_count,

        "unique_ratio":
        round(unique_ratio, 4),

        "semantic_type":
        semantic_type,

        "reasons":
        reasons
    }