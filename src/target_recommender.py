TARGET_KEYWORDS = [
    "target",
    "label",
    "class",
    "price",
    "sales",
    "salary",
    "income",
    "profit",
    "revenue",
    "default",
    "churn",
    "rating",
    "score",
    "amount",
    "cost"
]

ID_KEYWORDS = [
    "id",
    "customer_id",
    "transaction_id",
    "order_id"
]

DATE_KEYWORDS = [
    "date",
    "time",
    "timestamp",
    "created",
    "updated"
]


def recommend_targets(
    df,
    profiles,
    schema
):

    recommendations = []

    for col in df.columns:

        score = 0

        reasons = []

        col_lower = col.lower()

        profile = profiles[col]

        semantic_type = (
            schema[col]["semantic_type"]
        )

        unique_ratio = (
            profile["unique_ratio"]
        )

        unique_count = (
            profile["unique_count"]
        )

        missing_pct = (
            profile["missing_pct"]
        )

        # =====================================
        # IDENTIFIER PENALTY
        # =====================================

        if semantic_type == "identifier":

            score -= 100

            reasons.append(
                "Identifier column"
            )

        if any(
            keyword in col_lower
            for keyword in ID_KEYWORDS
        ):

            score -= 50

            reasons.append(
                "ID keyword detected"
            )

        # =====================================
        # DATETIME PENALTY
        # =====================================

        if semantic_type == "datetime":

            score -= 50

            reasons.append(
                "Datetime column"
            )

        if any(
            keyword in col_lower
            for keyword in DATE_KEYWORDS
        ):

            score -= 30

            reasons.append(
                "Date keyword detected"
            )

        # =====================================
        # TARGET KEYWORDS
        # =====================================

        if any(
            keyword in col_lower
            for keyword in TARGET_KEYWORDS
        ):

            score += 40

            reasons.append(
                "Target keyword detected"
            )

        # =====================================
        # MISSING VALUES
        # =====================================

        if missing_pct < 20:

            score += 10

            reasons.append(
                "Low missing values"
            )

        elif missing_pct > 50:

            score -= 30

            reasons.append(
                "High missing values"
            )

        # =====================================
        # CARDINALITY
        # =====================================

        if 0.05 <= unique_ratio <= 0.95:

            score += 20

            reasons.append(
                "Healthy cardinality"
            )

        if unique_ratio > 0.95:

            score -= 20

            reasons.append(
                "Very high cardinality"
            )

        # =====================================
        # NUMERIC BONUS
        # =====================================

        if semantic_type == "numeric":

            score += 20

            reasons.append(
                "Numeric target candidate"
            )

        # =====================================
        # CURRENCY BONUS
        # =====================================

        if semantic_type == "currency":

            score += 25

            reasons.append(
                "Currency target candidate"
            )

        # =====================================
        # PERCENTAGE BONUS
        # =====================================

        if semantic_type == "percentage":

            score += 20

            reasons.append(
                "Percentage target candidate"
            )

        # =====================================
        # BOOLEAN BONUS
        # =====================================

        if semantic_type == "boolean":

            score += 25

            reasons.append(
                "Boolean target candidate"
            )

        # =====================================
        # CATEGORICAL BONUS
        # =====================================

        if semantic_type == "categorical":

            score += 10

            reasons.append(
                "Categorical target candidate"
            )

        # =====================================
        # TEXT PENALTY
        # =====================================

        if semantic_type == "text":

            score -= 20

            reasons.append(
                "Text columns rarely make targets"
            )

        # =====================================
        # CONSTANT COLUMN
        # =====================================

        if unique_count <= 1:

            score -= 100

            reasons.append(
                "Constant column"
            )

        # =====================================
        # FINAL RECORD
        # =====================================

        recommendations.append(
            {
                "column": col,

                "score": score,

                "confidence":
                min(
                    max(score, 0),
                    100
                ),

                "semantic_type":
                semantic_type,

                "reasons":
                ", ".join(reasons)
            }
        )

    recommendations = sorted(
        recommendations,
        key=lambda x: x["score"],
        reverse=True
    )

    return recommendations