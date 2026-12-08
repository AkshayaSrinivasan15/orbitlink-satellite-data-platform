
from pathlib import Path

from src.batch_control import (
    initialize_database,
    calculate_checksum,
    should_process,
    mark_running,
    mark_success,
    mark_failed,
    display_batches
)

from src.transform_satellite_data import (
    BRONZE_DIR,
    SILVER_DIR,
    QUARANTINE_DIR,
    CONFIG_FILE,
    load_config,
    get_ingestion_timestamp,
    run_silver_pipeline
)


# ==================================================
# 1. DISCOVER BRONZE SNAPSHOTS
# ==================================================

def discover_batches():

    files = list(
        BRONZE_DIR.glob("satellites_*.csv")
    )

    return sorted(
        files,
        key=get_ingestion_timestamp
    )


# ==================================================
# 2. CHECK OUTPUT AVAILABILITY
# ==================================================

def outputs_exist(batch_id):

    silver_file = (
        SILVER_DIR / f"{batch_id}_validated.csv"
    )

    quarantine_file = (
        QUARANTINE_DIR / f"{batch_id}_rejected.csv"
    )

    return (
        silver_file.is_file()
        and quarantine_file.is_file()
    )


# ==================================================
# 3. INCREMENTAL PIPELINE
# ==================================================

def run_incremental_pipeline():

    print("=" * 60)
    print("ORBITLINK - INCREMENTAL PIPELINE")
    print("=" * 60)

    initialize_database()

    config = load_config()

    config_checksum = calculate_checksum(
        CONFIG_FILE
    )

    files = discover_batches()

    print("\nDiscovered batches:", len(files))

    processed = 0
    skipped = 0
    failed = 0

    for file_path in files:

        batch_id = file_path.stem

        print("\n" + "-" * 60)
        print("Batch:", batch_id)

        file_checksum = calculate_checksum(
            file_path
        )

        process_required, reason = should_process(
            batch_id,
            file_checksum,
            config_checksum
        )

        # Recover missing output files.
        if not process_required:

            if not outputs_exist(batch_id):

                process_required = True

                reason = "OUTPUT_FILES_MISSING"

        print("Decision:", reason)

        if not process_required:

            skipped += 1

            print("Skipping unchanged batch.")

            continue

        mark_running(
            batch_id,
            file_path.name,
            file_checksum,
            config_checksum,
            config["config_version"]
        )

        try:

            result = run_silver_pipeline(
                file_path
            )

            # Detect source or config modifications
            # during processing.
            if calculate_checksum(
                file_path
            ) != file_checksum:

                raise RuntimeError(
                    "Source changed during processing."
                )

            if calculate_checksum(
                CONFIG_FILE
            ) != config_checksum:

                raise RuntimeError(
                    "Configuration changed during processing."
                )

            if not outputs_exist(batch_id):

                raise RuntimeError(
                    "Expected output files are missing."
                )

            mark_success(
                batch_id,
                result["input_records"],
                result["silver_records"],
                result["quarantine_records"]
            )

            processed += 1

            print("Batch status: SUCCESS")

        except Exception as error:

            mark_failed(
                batch_id,
                str(error)
            )

            failed += 1

            print("Batch status: FAILED")
            print("Error:", error)


    # ==============================================
    # 4. EXECUTION SUMMARY
    # ==============================================

    print("\n" + "=" * 60)
    print("INCREMENTAL EXECUTION SUMMARY")
    print("=" * 60)

    print("Discovered batches:", len(files))
    print("Processed batches:", processed)
    print("Skipped batches:", skipped)
    print("Failed batches:", failed)

    assert len(files) == (
        processed + skipped + failed
    )

    print("\n--- BATCH CONTROL TABLE ---")

    display_batches()

    return failed


# ==================================================
# 5. EXECUTION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    failed_batches = run_incremental_pipeline()

    if failed_batches:
        raise SystemExit(1)
