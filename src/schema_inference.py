import pandas as pd


def infer_schema(df):

    schema = {}

    total_rows = len(df)

    CATEGORY_KEYWORDS = [
        "city",
        "cities",
        "country",
        "state",
        "locality",
        "cuisine",
        "category",
        "type"
    ]

    for col in df.columns:

        series = df[col]

        semantic_type = "unknown"

        unique_count = series.nunique(
            dropna=True
        )

        unique_ratio = (
            unique_count /
            max(total_rows, 1)
        )

        col_lower = col.lower()

        sample = (
            series
            .dropna()
            .astype(str)
        )

        # =====================================
        # IDENTIFIER DETECTION
        # =====================================

        if (
            "id" in col_lower
            or col_lower.endswith("_id")
            or (
                unique_ratio > 0.95
                and unique_count > 100
            )
        ):

            semantic_type = "identifier"

        # =====================================
        # CATEGORY KEYWORDS
        # =====================================

        elif any(
            keyword in col_lower
            for keyword in CATEGORY_KEYWORDS
        ):

            semantic_type = "categorical"

        # =====================================
        # CODE COLUMNS
        # =====================================

        elif (
            "code" in col_lower
            and unique_count < 100
        ):

            semantic_type = "categorical"

        # =====================================
        # CURRENCY VALUE DETECTION
        # =====================================

        elif len(sample) > 0:

            currency_ratio = sample.str.contains(
                r"^\s*(₹|Rs\.?|USD|EUR|\$)\s*\d",
                regex=True
            ).mean()

            if currency_ratio > 0.80:

                semantic_type = "currency"

        # =====================================
        # PERCENTAGE DETECTION
        # =====================================

        if semantic_type == "unknown":

            if len(sample) > 0:

                percentage_ratio = (
                    sample
                    .str.contains(
                        "%",
                        regex=False
                    )
                    .mean()
                )

                if percentage_ratio > 0.80:

                    semantic_type = "percentage"

        # =====================================
        # BOOLEAN DETECTION
        # =====================================

        if semantic_type == "unknown":

            unique_values = set(
                series
                .dropna()
                .astype(str)
                .str.lower()
                .unique()
            )

            boolean_patterns = {
                "yes",
                "no",
                "true",
                "false",
                "0",
                "1"
            }

            if (
                len(unique_values) > 0
                and unique_values.issubset(
                    boolean_patterns
                )
            ):

                semantic_type = "boolean"

        # =====================================
        # DATETIME DETECTION
        # =====================================

        if semantic_type == "unknown":

            if (
                "date" in col_lower
                or "time" in col_lower
                or "timestamp" in col_lower
            ):

                semantic_type = "datetime"

        # =====================================
        # NUMERIC DETECTION
        # =====================================

        if semantic_type == "unknown":

            if pd.api.types.is_numeric_dtype(
                series
            ):

                semantic_type = "numeric"

            elif len(sample) > 0:

                cleaned = (
                    sample
                    .str.replace(
                        r"[,\s]",
                        "",
                        regex=True
                    )
                    .str.replace(
                        r"[^0-9.\-]",
                        "",
                        regex=True
                    )
                )

                numeric_ratio = (
                    pd.to_numeric(
                        cleaned,
                        errors="coerce"
                    )
                    .notna()
                    .mean()
                )

                if numeric_ratio > 0.90:

                    semantic_type = "numeric"

        # =====================================
        # TEXT / CATEGORICAL
        # =====================================

        if semantic_type == "unknown":

            avg_length = (
                series
                .dropna()
                .astype(str)
                .str.len()
                .mean()
            )

            if pd.isna(avg_length):

                avg_length = 0

            if avg_length > 40:

                semantic_type = "text"

            elif (
                unique_count <
                min(
                    200,
                    total_rows * 0.20
                )
            ):

                semantic_type = "categorical"

            else:

                semantic_type = "text"

        # =====================================
        # SAVE SCHEMA
        # =====================================

        schema[col] = {

            "storage_dtype":
            str(series.dtype),

            "semantic_type":
            semantic_type,

            "unique_count":
            int(unique_count),

            "unique_ratio":
            round(
                unique_ratio,
                4
            ),

            "missing_pct":
            round(
                series.isnull()
                .mean() * 100,
                2
            ),

            "sample_values":
            (
                series
                .dropna()
                .astype(str)
                .head(3)
                .tolist()
            )
        }

    return schema