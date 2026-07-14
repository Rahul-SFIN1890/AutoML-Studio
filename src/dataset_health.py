import numpy as np


def get_dataset_health(
    df,
    schema
):

    # ======================================
    # BASIC INFORMATION
    # ======================================

    total_rows = len(df)

    total_columns = len(df.columns)

    duplicate_rows = int(
        df.duplicated().sum()
    )

    missing_cells = int(
        df.isnull().sum().sum()
    )

    missing_pct = round(
        (
            missing_cells
            /
            (
                total_rows
                * total_columns
            )
        ) * 100,
        2
    )

    memory_mb = round(
        df.memory_usage(
            deep=True
        ).sum()
        /
        1024
        /
        1024,
        2
    )

    # ======================================
    # SCHEMA TYPE COUNTS
    # ======================================

    numerical_cols = []

    categorical_cols = []

    boolean_cols = []

    text_cols = []

    datetime_cols = []

    identifier_cols = []

    currency_cols = []

    percentage_cols = []

    for col in schema:

        semantic = schema[col][
            "semantic_type"
        ]

        if semantic == "numeric":

            numerical_cols.append(col)

        elif semantic == "currency":

            currency_cols.append(col)

        elif semantic == "percentage":

            percentage_cols.append(col)

        elif semantic == "categorical":

            categorical_cols.append(col)

        elif semantic == "boolean":

            boolean_cols.append(col)

        elif semantic == "text":

            text_cols.append(col)

        elif semantic == "datetime":

            datetime_cols.append(col)

        elif semantic == "identifier":

            identifier_cols.append(col)

    # ======================================
    # COLUMN QUALITY CHECKS
    # ======================================

    constant_columns = []

    empty_columns = []

    high_missing_columns = []

    high_cardinality_columns = []

    potential_id_columns = []

    for col in df.columns:

        unique_count = (
            df[col]
            .nunique(
                dropna=True
            )
        )

        missing_ratio = (
            df[col]
            .isnull()
            .mean()
        )

        # --------------------------

        if unique_count <= 1:

            constant_columns.append(
                col
            )

        # --------------------------

        if df[col].isnull().all():

            empty_columns.append(
                col
            )

        # --------------------------

        if missing_ratio >= 0.70:

            high_missing_columns.append(
                col
            )

        # --------------------------

        if unique_count > 0:

            cardinality_ratio = (
                unique_count
                /
                total_rows
            )

            if cardinality_ratio > 0.95:

                high_cardinality_columns.append(
                    col
                )

        # --------------------------

        semantic = schema[col][
            "semantic_type"
        ]

        if semantic == "identifier":

            potential_id_columns.append(
                col
            )

    # ======================================
    # INFINITE VALUES
    # ======================================

    infinite_values = int(

        np.isinf(

            df.select_dtypes(
                include=np.number
            )

        ).sum().sum()

    )

    # ======================================
    # HEALTH SCORE
    # ======================================

    health_score = 100

    health_score -= min(

        len(high_missing_columns) * 5,

        30

    )

    health_score -= min(

        len(constant_columns) * 5,

        20

    )

    health_score -= min(

        duplicate_rows // 100,

        20

    )

    health_score = max(
        0,
        health_score
    )

    # ======================================
    # RETURN
    # ======================================

    return {

        "rows":
        total_rows,

        "columns":
        total_columns,

        "numerical_columns":
        (
            len(numerical_cols)
            +
            len(currency_cols)
            +
            len(percentage_cols)
        ),

        "categorical_columns":
        (
            len(categorical_cols)
            +
            len(boolean_cols)
            +
            len(text_cols)
        ),

        "datetime_columns":
        len(datetime_cols),

        "identifier_columns":
        len(identifier_cols),

        "currency_columns":
        len(currency_cols),

        "percentage_columns":
        len(percentage_cols),

        "duplicate_rows":
        duplicate_rows,

        "missing_cells":
        missing_cells,

        "missing_pct":
        missing_pct,

        "memory_mb":
        memory_mb,

        "constant_columns":
        constant_columns,

        "empty_columns":
        empty_columns,

        "high_missing_columns":
        high_missing_columns,

        "high_cardinality_columns":
        high_cardinality_columns,

        "potential_id_columns":
        potential_id_columns,

        "infinite_values":
        infinite_values,

        "health_score":
        health_score
    }
