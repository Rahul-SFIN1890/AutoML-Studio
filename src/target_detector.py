def recommend_target(df):

    scores = {}

    keywords = [
        "target",
        "label",
        "price",
        "sales",
        "salary",
        "income",
        "profit",
        "revenue",
        "default",
        "churn"
    ]

    for col in df.columns:

        score = 0

        if "id" in col.lower():
            score -= 10

        if col.lower() in keywords:
            score += 5

        if df[col].nunique() > 20:
            score += 2

        scores[col] = score

    best_target = max(scores, key=scores.get)

    return best_target, scores