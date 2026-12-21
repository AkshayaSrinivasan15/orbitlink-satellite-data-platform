import json
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.sql.window import Window


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    PROJECT_ROOT / "config" / "validation_rules.json"
)


# --------------------------------------------------
# 1. LOAD VALIDATION CONFIGURATION
# --------------------------------------------------

def load_config(config_path=CONFIG_PATH):

    with open(
        config_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        config = json.load(file)

    expected_policy = {
        "reject_invalid_records": True,
        "retain_warning_records": True,
        "fail_on_missing_columns": True
    }

    if config["quality_policy"] != expected_policy:

        raise ValueError(
            "Unsupported validation policy."
        )

    return config


# --------------------------------------------------
# 2. VALIDATE SATELLITE DATA
# --------------------------------------------------

def validate_satellite_data(df, config):

    # Validate required source and metadata columns.

    required_columns = (
        config["required_columns"]
        + ["BATCH_ID", "SOURCE_FILE", "_rescued_data"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    errors = []
    warnings = []

    # ----------------------------------------------
    # Required field validation
    # ----------------------------------------------

    for column in config["required_columns"]:

        missing = (
            F.col(column).isNull() |
            (F.trim(F.col(column)) == "")
        )

        errors.append(
            F.when(missing, f"MISSING_{column}")
        )

    # ----------------------------------------------
    # Timestamp parsing
    # ----------------------------------------------

    df = df.withColumn(
        "INGESTION_TIMESTAMP",
        F.try_to_timestamp(
            F.regexp_extract(
                F.col("BATCH_ID"),
                r"^satellites_(\d{8}T\d{6}Z)$",
                1
            ),
            F.lit("yyyyMMdd'T'HHmmss'Z'")
        )
    ).withColumn(
        "PARSED_EPOCH",
        F.try_to_timestamp(F.col("EPOCH"))
    )

    errors.append(
        F.when(
            F.col("PARSED_EPOCH").isNull(),
            "INVALID_EPOCH"
        )
    )

    errors.append(
        F.when(
            F.col("INGESTION_TIMESTAMP").isNull(),
            "INVALID_INGESTION_TIMESTAMP"
        )
    )

    # ----------------------------------------------
    # Numerical conversion and integrity
    # ----------------------------------------------

    for column in config["numeric_columns"]:

        parsed_column = f"PARSED_{column}"

        df = df.withColumn(
            parsed_column,
            F.expr(f"try_cast(`{column}` AS DOUBLE)")
        )

        value = F.col(parsed_column)

        raw_present = (
            F.col(column).isNotNull() &
            (F.trim(F.col(column)) != "")
        )

        errors.append(
            F.when(
                raw_present &
                (value.isNull() | F.isnan(value)),
                f"INVALID_NUMERIC_{column}"
            )
        )

        errors.append(
            F.when(
                F.abs(value) == F.lit(float("inf")),
                f"INFINITE_{column}"
            )
        )

    # ----------------------------------------------
    # Integer validation
    # ----------------------------------------------

    for column in config["integer_columns"]:

        value = F.col(f"PARSED_{column}")

        finite = (
            value.isNotNull() &
            (~F.isnan(value)) &
            (F.abs(value) != F.lit(float("inf")))
        )

        errors.append(
            F.when(
                finite & (value != F.rint(value)),
                f"NON_INTEGER_{column}"
            )
        )

        errors.append(
            F.when(
                finite &
                F.expr(
                    f"try_cast(`PARSED_{column}` AS BIGINT)"
                ).isNull(),
                f"INTEGER_OVERFLOW_{column}"
            )
        )

    # ----------------------------------------------
    # Duplicate detection within each batch
    # ----------------------------------------------

    duplicate_window = Window.partitionBy(
        "BATCH_ID",
        "PARSED_NORAD_CAT_ID"
    )

    df = df.withColumn(
        "DUPLICATE_COUNT",
        F.count("*").over(duplicate_window)
    )

    errors.append(
        F.when(
            F.col("PARSED_NORAD_CAT_ID").isNotNull() &
            (~F.isnan("PARSED_NORAD_CAT_ID")) &
            (F.col("DUPLICATE_COUNT") > 1),
            "DUPLICATE_NORAD_CAT_ID"
        )
    )

    # ----------------------------------------------
    # Physical range validation
    # ----------------------------------------------

    for column, rule in config["range_rules"].items():

        value = F.col(f"PARSED_{column}")

        invalid = F.lit(False)

        if rule["min"] is not None:

            if rule["min_inclusive"]:
                invalid = invalid | (value < rule["min"])
            else:
                invalid = invalid | (value <= rule["min"])

        if rule["max"] is not None:

            if rule["max_inclusive"]:
                invalid = invalid | (value > rule["max"])
            else:
                invalid = invalid | (value >= rule["max"])

        errors.append(
            F.when(
                invalid,
                f"OUT_OF_RANGE_{column}"
            )
        )

    # ----------------------------------------------
    # Rescued data validation
    # ----------------------------------------------

    errors.append(
        F.when(
            F.col("_rescued_data").isNotNull(),
            "RESCUED_DATA_PRESENT"
        )
    )

    # ----------------------------------------------
    # Orbital freshness validation
    # ----------------------------------------------

    df = df.withColumn(
        "AGE_AT_INGESTION_DAYS",
        (
            F.unix_micros("INGESTION_TIMESTAMP") -
            F.unix_micros("PARSED_EPOCH")
        ) / 86400000000.0
    )

    stale_days = config["freshness_rules"][
        "stale_warning_days"
    ]

    warnings.append(
        F.when(
            F.col("AGE_AT_INGESTION_DAYS") > stale_days,
            f"STALE_EPOCH_GT_{stale_days}D"
        )
    )

    if config["freshness_rules"]["flag_future_epochs"]:

        warnings.append(
            F.when(
                F.col("AGE_AT_INGESTION_DAYS") < 0,
                "FUTURE_EPOCH"
            )
        )

    # ----------------------------------------------
    # Consolidate validation results
    # ----------------------------------------------

    df = df.withColumn(
        "ERROR_ARRAY",
        F.filter(
            F.array(*errors),
            lambda value: value.isNotNull()
        )
    ).withColumn(
        "WARNING_ARRAY",
        F.filter(
            F.array(*warnings),
            lambda value: value.isNotNull()
        )
    )

    df = df.withColumn(
        "DQ_STATUS",
        F.when(
            F.size("ERROR_ARRAY") > 0,
            "FAIL"
        ).when(
            F.size("WARNING_ARRAY") > 0,
            "WARNING"
        ).otherwise("PASS")
    )

    df = df.withColumn(
        "DQ_ERRORS",
        F.concat_ws("|", "ERROR_ARRAY")
    ).withColumn(
        "DQ_WARNINGS",
        F.concat_ws("|", "WARNING_ARRAY")
    ).withColumn(
        "DQ_CONFIG_VERSION",
        F.lit(config["config_version"])
    )

    return df


# --------------------------------------------------
# 3. PREPARE SILVER AND QUARANTINE DATAFRAMES
# --------------------------------------------------

def split_validated_data(
    validated_df,
    config,
    processed_at=None
):

    if processed_at is None:

        processed_timestamp = F.current_timestamp()

    else:

        processed_timestamp = (
            F.lit(processed_at).cast("timestamp")
        )

    validated_df = validated_df.withColumn(
        "PROCESSED_TIMESTAMP",
        processed_timestamp
    )

    # Accepted records

    silver_df = validated_df.filter(
        F.col("DQ_STATUS").isin("PASS", "WARNING")
    )

    for column in config["numeric_columns"]:

        data_type = (
            "long"
            if column in config["integer_columns"]
            else "double"
        )

        silver_df = silver_df.withColumn(
            column,
            F.col(f"PARSED_{column}").cast(data_type)
        )

    silver_df = silver_df.withColumn(
        "EPOCH",
        F.col("PARSED_EPOCH")
    )

    metadata_columns = [
        "BATCH_ID",
        "SOURCE_FILE",
        "INGESTION_TIMESTAMP",
        "PROCESSED_TIMESTAMP",
        "AGE_AT_INGESTION_DAYS",
        "DQ_STATUS",
        "DQ_ERRORS",
        "DQ_WARNINGS",
        "DQ_CONFIG_VERSION"
    ]

    silver_df = silver_df.select(
        *config["required_columns"],
        *metadata_columns
    )

    # Rejected records retain original source values.

    quarantine_df = validated_df.filter(
        F.col("DQ_STATUS") == "FAIL"
    ).select(
        *config["required_columns"],
        *metadata_columns,
        "_rescued_data"
    )

    return silver_df, quarantine_df