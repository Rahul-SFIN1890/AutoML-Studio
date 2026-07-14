import pandas as pd


SUPPORTED_FORMATS = [
    ".csv",
    ".xlsx"
]


def load_dataset(uploaded_file):
    """
    Load dataset from uploaded file.

    Returns
    -------
    dict
        {
            "dataframe": pd.DataFrame,
            "filename": str,
            "file_type": str,
            "rows": int,
            "columns": int,
            "memory_mb": float
        }
    """

    try:

        filename = uploaded_file.name
        lower_name = filename.lower()

        # ==========================
        # LOAD FILE
        # ==========================

        if lower_name.endswith(".csv"):

            try:
                df = pd.read_csv(uploaded_file)

            except UnicodeDecodeError:

                uploaded_file.seek(0)

                df = pd.read_csv(
                    uploaded_file,
                    encoding="latin1"
                )

            file_type = "csv"

        elif lower_name.endswith(".xlsx"):

            df = pd.read_excel(
                uploaded_file
            )

            file_type = "xlsx"

        else:

            raise ValueError(
                f"Unsupported file format: {filename}"
            )

        # ==========================
        # VALIDATION
        # ==========================

        if df.empty:

            raise ValueError(
                "Uploaded dataset is empty."
            )

        # ==========================
        # REMOVE DUPLICATE COLUMNS
        # ==========================

        df = df.loc[
            :,
            ~df.columns.duplicated()
        ]

        # ==========================
        # DATASET METADATA
        # ==========================

        rows, columns = df.shape

        memory_mb = round(
            df.memory_usage(
                deep=True
            ).sum()
            / (1024 ** 2),
            2
        )

        return {

            "dataframe": df,

            "filename": filename,

            "file_type": file_type,

            "rows": rows,

            "columns": columns,

            "memory_mb": memory_mb
        }

    except Exception as e:

        raise RuntimeError(
            f"Dataset loading failed: {str(e)}"
        )