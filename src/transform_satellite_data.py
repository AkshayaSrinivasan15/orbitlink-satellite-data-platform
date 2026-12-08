
from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
QUARANTINE_DIR = PROJECT_ROOT / "data" / "quarantine"
LOG_DIR = PROJECT_ROOT / "logs"

CONFIG_FILE = (
    PROJECT_ROOT / "config" / "validation_rules.json"
)

for directory in [SILVER_DIR, QUARANTINE_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD VALIDATION CONFIGURATION
# ==================================================

def load_config():

    with open(CONFIG_FILE, "r", encoding="utf-8-sig") as file:
        config = json.load(file)

    expected_policy = {
        "reject_invalid_records": True,
        "retain_warning_records": True,
        "fail_on_missing_columns": True
    }

    if config["quality_policy"] != expected_policy:
        raise ValueError(
            "Unsupported quality policy configuration."
        )

    return config

# ==================================================
# 3. SELECT LATEST BRONZE SNAPSHOT
# ==================================================

def get_latest_bronze_file():

    files = list(BRONZE_DIR.glob("satellites_*.csv"))

    if not files:
        raise FileNotFoundError(
            "No Bronze satellite files found."
        )

    return max(files, key=lambda file: file.name)

# ==================================================
# 4. EXTRACT INGESTION TIMESTAMP
# ==================================================

def get_ingestion_timestamp(file_path):

    timestamp = file_path.stem.replace(
        "satellites_", ""
    )

    return datetime.strptime(
        timestamp,
        "%Y%m%dT%H%M%SZ"
    ).replace(tzinfo=timezone.utc)

# ==================================================
# 5. SCHEMA VALIDATION
# ==================================================

def validate_schema(df, config):

    missing_columns = [
        column
        for column in config["required_columns"]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Bronze dataset is empty.")

# ==================================================
# 6. RECORD-LEVEL VALIDATION
# ==================================================

def validate_records(raw_df, config, ingestion_time):

    df = raw_df.copy()

    errors = [[] for _ in range(len(df))]
    warnings = [[] for _ in range(len(df))]

    rule_counts = {}

    def add_issue(mask, reason, target):

        mask = mask.fillna(False).to_numpy(dtype=bool)

        positions = np.flatnonzero(mask)

        rule_counts[reason] = int(len(positions))

        for position in positions:
            target[position].append(reason)

    # ----------------------------------------------
    # A. Missing values
    # ----------------------------------------------

    for column in config["required_columns"]:

        missing = (
            df[column].isna()
            | df[column].astype("string").str.strip().eq("")
        )

        add_issue(
            missing,
            f"MISSING_{column}",
            errors
        )

    # ----------------------------------------------
    # B. Numeric type validation
    # ----------------------------------------------

    for column in config["numeric_columns"]:

        original = df[column].copy()

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid_numeric = (
            original.notna()
            & df[column].isna()
        )

        add_issue(
            invalid_numeric,
            f"INVALID_NUMERIC_{column}",
            errors
        )

        infinite = pd.Series(
            np.isinf(
                df[column].to_numpy(
                    dtype=float,
                    na_value=np.nan
                )
            ),
            index=df.index
        )

        add_issue(
            infinite,
            f"INFINITE_{column}",
            errors
        )

    # ----------------------------------------------
    # C. Integer validation
    # ----------------------------------------------

    for column in config["integer_columns"]:

        values = df[column]

        finite = values.notna() & np.isfinite(values)

        invalid_integer = pd.Series(
            False,
            index=df.index
        )

        invalid_integer.loc[finite] = (
            values.loc[finite] % 1 != 0
        )

        add_issue(
            invalid_integer,
            f"NON_INTEGER_{column}",
            errors
        )

    # ----------------------------------------------
    # D. Duplicate detection
    # ----------------------------------------------

    unique_key = config["unique_key"]

    duplicate_mask = (
        df[unique_key].notna()
        & df[unique_key].duplicated(keep=False)
    )

    add_issue(
        duplicate_mask,
        f"DUPLICATE_{unique_key}",
        errors
    )

    # ----------------------------------------------
    # E. Orbital range validation
    # ----------------------------------------------

    for column, rule in config["range_rules"].items():

        values = df[column]

        invalid = pd.Series(
            False,
            index=df.index
        )

        if rule["min"] is not None:

            if rule["min_inclusive"]:
                invalid |= values < rule["min"]
            else:
                invalid |= values <= rule["min"]

        if rule["max"] is not None:

            if rule["max_inclusive"]:
                invalid |= values > rule["max"]
            else:
                invalid |= values >= rule["max"]

        add_issue(
            invalid,
            f"OUT_OF_RANGE_{column}",
            errors
        )

    # ----------------------------------------------
    # F. Epoch timestamp validation
    # ----------------------------------------------

    df["EPOCH"] = pd.to_datetime(
        df["EPOCH"],
        utc=True,
        errors="coerce",
        format="ISO8601"
    )

    add_issue(
        df["EPOCH"].isna(),
        "INVALID_EPOCH",
        errors
    )

    # ----------------------------------------------
    # G. Signed freshness calculation
    # ----------------------------------------------

    df["AGE_AT_INGESTION_DAYS"] = (
        ingestion_time - df["EPOCH"]
    ).dt.total_seconds() / 86400

    age = df["AGE_AT_INGESTION_DAYS"]

    stale_days = config["freshness_rules"][
        "stale_warning_days"
    ]

    add_issue(
        age > stale_days,
        f"STALE_EPOCH_GT_{stale_days}D",
        warnings
    )

    if config["freshness_rules"]["flag_future_epochs"]:

        add_issue(
            age < 0,
            "FUTURE_EPOCH",
            warnings
        )

    # ----------------------------------------------
    # H. Assign final quality status
    # ----------------------------------------------

    df["DQ_ERRORS"] = [
        "|".join(issues)
        for issues in errors
    ]

    df["DQ_WARNINGS"] = [
        "|".join(issues)
        for issues in warnings
    ]

    df["DQ_STATUS"] = [
        "FAIL" if error
        else "WARNING" if warning
        else "PASS"
        for error, warning in zip(errors, warnings)
    ]

    return df, rule_counts

# ==================================================
# 7. ADD DATA LINEAGE METADATA
# ==================================================

def add_metadata(
    df,
    file_path,
    ingestion_time,
    processed_time,
    config
):

    df["BATCH_ID"] = file_path.stem

    df["SOURCE_FILE"] = file_path.name

    df["INGESTION_TIMESTAMP"] = ingestion_time

    df["PROCESSED_TIMESTAMP"] = processed_time

    df["DQ_CONFIG_VERSION"] = config["config_version"]

    return df

# ==================================================
# 8. SAVE SILVER AND QUARANTINE DATA
# ==================================================

def save_outputs(df, raw_df, batch_id, config):

    silver = df.loc[
        df["DQ_STATUS"].isin(["PASS", "WARNING"])
    ].copy()

    failed = df.loc[
        df["DQ_STATUS"] == "FAIL"
    ].copy()

    # Preserve original values in quarantine.
    quarantine = raw_df.loc[failed.index].copy()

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

    for column in metadata_columns:
        quarantine[column] = failed[column]

    # Enforce integer types on accepted records.
    for column in config["integer_columns"]:
        silver[column] = silver[column].astype("Int64")

    silver_file = (
        SILVER_DIR / f"{batch_id}_validated.csv"
    )

    quarantine_file = (
        QUARANTINE_DIR / f"{batch_id}_rejected.csv"
    )

    silver.to_csv(silver_file, index=False)

    quarantine.to_csv(quarantine_file, index=False)

    return silver_file, quarantine_file

# ==================================================
# 9. SAVE BATCH AUDIT LOG
# ==================================================

def save_audit_log(audit, run_id):

    log_file = LOG_DIR / f"audit_{run_id}.json"

    with open(log_file, "w", encoding="utf-8") as file:

        json.dump(
            audit,
            file,
            indent=4
        )

    return log_file

# ==================================================
# 10. MAIN SILVER PIPELINE
# ==================================================

#def run_silver_pipeline():
def run_silver_pipeline(file_path=None):

    start_time = time.perf_counter()

    processed_time = datetime.now(timezone.utc)

    run_id = processed_time.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    audit = {
        "run_id": run_id,
        "pipeline": "orbitlink_silver",
        "processed_timestamp": processed_time.isoformat(),
        "status": "RUNNING"
    }

    print("=" * 60)
    print("ORBITLINK - ADVANCED SILVER PIPELINE")
    print("=" * 60)

    try:

        config = load_config()

        #file_path = get_latest_bronze_file()
        if file_path is None:
            file_path = get_latest_bronze_file()
        else:
            file_path = Path(file_path)

        ingestion_time = get_ingestion_timestamp(
            file_path
        )

        batch_id = file_path.stem

        audit.update({
            "batch_id": batch_id,
            "source_file": file_path.name,
            "config_version": config["config_version"],
            "ingestion_timestamp": ingestion_time.isoformat()
        })

        print("\nConfiguration version:",
              config["config_version"])

        print("Source file:", file_path.name)

        print("Ingestion time:", ingestion_time)

        #raw_df = pd.read_csv(file_path)

        raw_df = pd.read_csv(
            file_path,
            dtype=str,
            keep_default_na=False
        )

        audit["input_records"] = len(raw_df)

        print("Input records:", len(raw_df))

        validate_schema(raw_df, config)

        print("\nSchema validation: PASS")

        validated, rule_counts = validate_records(
            raw_df,
            config,
            ingestion_time
        )

        validated = add_metadata(
            validated,
            file_path,
            ingestion_time,
            processed_time,
            config
        )

        counts = validated["DQ_STATUS"].value_counts()

        passed = int(counts.get("PASS", 0))
        warned = int(counts.get("WARNING", 0))
        failed = int(counts.get("FAIL", 0))

        silver_count = passed + warned

        # Record reconciliation
        if silver_count + failed != len(raw_df):

            raise ValueError(
                "Record reconciliation failed."
            )

        print("\n--- DATA QUALITY SUMMARY ---")

        print("PASS:", passed)
        print("WARNING:", warned)
        print("FAIL:", failed)

        print("\n--- DETECTED ISSUES ---")

        for rule, count in rule_counts.items():

            if count > 0:
                print(f"{rule}: {count}")

        print("\nRecord reconciliation: PASS")

        silver_file, quarantine_file = save_outputs(
            validated,
            raw_df,
            batch_id,
            config
        )

        audit.update({
            "passed_records": passed,
            "warning_records": warned,
            "failed_records": failed,
            "silver_records": silver_count,
            "quarantine_records": failed,
            "acceptance_rate_pct": round(
                silver_count / len(raw_df) * 100, 4
            ),
            "rule_counts": rule_counts,
            "silver_file": str(silver_file),
            "quarantine_file": str(quarantine_file),
            "status": (
                "FAILED_ALL_RECORDS" if silver_count == 0
                else "SUCCESS_WITH_ISSUES" if warned or failed
                else "SUCCESS"
            )
        })

        print("\n--- OUTPUT FILES ---")

        print("Silver:", silver_file)

        print("Quarantine:", quarantine_file)

        if silver_count == 0:
            raise ValueError("All records failed validation.")
        return {
            "input_records": len(raw_df),
            "silver_records": silver_count,
            "quarantine_records": failed
        }

    except Exception as error:

        if audit["status"] != "FAILED_ALL_RECORDS":
            audit["status"] = "FAILED"

        audit["error_message"] = str(error)

        print("\nPipeline failed:", error)

        raise

    finally:

        duration = time.perf_counter() - start_time

        audit["processing_duration_seconds"] = round(
            duration, 4
        )

        log_file = save_audit_log(audit, run_id)

        print("\nAudit log:", log_file)

        print(f"Processing duration: {duration:.4f} seconds")

        print("Pipeline status:", audit["status"])

# ==================================================
# 11. EXECUTION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    run_silver_pipeline()