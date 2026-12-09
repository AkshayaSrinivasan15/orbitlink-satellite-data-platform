from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import argparse
import json
import math
import shutil
import tempfile

import pandas as pd

from src.batch_control import calculate_checksum

from src.propagate_satellite import (
    SILVER_DIR,
    GOLD_DIR,
    load_satellite_record,
    build_satellite,
    propagate_satellite
)

from src.predict_satellite_passes import (
    STATION_CONFIG,
    PASS_COLUMNS,
    load_ground_stations,
    predict_passes
)

from src.analyze_satellite_communication import (
    analyze_pass,
    validate_communication_data,
    build_communication_summary
)


# --------------------------------------------------
# DEFAULT CONFIGURATION
# --------------------------------------------------

DEFAULT_SILVER_FILE = SILVER_DIR / (
    "satellites_20261130T143456Z_validated.csv"
)

RUNS_DIR = GOLD_DIR / "runs"

SAMPLE_COLUMNS = [
    "PASS_ID",
    "NORAD_CAT_ID",
    "OBJECT_NAME",
    "SOURCE_BATCH_ID",
    "STATION_ID",
    "ORBITAL_EPOCH",
    "SAMPLE_TIMESTAMP",
    "SECONDS_SINCE_AOS",
    "PROPAGATION_AGE_HOURS",
    "IS_AOS",
    "IS_MAX_ELEVATION",
    "IS_LOS",
    "ELEVATION_DEG",
    "AZIMUTH_DEG",
    "SLANT_RANGE_KM",
    "RANGE_RATE_KM_S",
    "REFERENCE_FREQUENCY_HZ",
    "DOPPLER_SHIFT_HZ",
    "PREDICTED_RECEIVED_FREQUENCY_HZ",
    "FREE_SPACE_PATH_LOSS_DB"
]

SUMMARY_COLUMNS = [
    "PASS_ID",
    "STATION_ID",
    "TOTAL_SAMPLES",
    "MIN_RANGE_KM",
    "MAX_RANGE_KM",
    "MIN_DOPPLER_HZ",
    "MAX_DOPPLER_HZ",
    "MIN_FSPL_DB",
    "MAX_FSPL_DB",
    "DOPPLER_SPAN_HZ"
]


# --------------------------------------------------
# GENERATE RUN IDENTIFIER
# --------------------------------------------------

def generate_run_id():

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    return f"{timestamp}_{uuid4().hex[:8]}"


# --------------------------------------------------
# VALIDATE PIPELINE PARAMETERS
# --------------------------------------------------

def validate_parameters(
    norad_ids,
    start_time,
    duration_hours,
    sample_interval
):

    if not norad_ids:
        raise ValueError("No satellites specified.")

    if len(norad_ids) != len(set(norad_ids)):
        raise ValueError("Duplicate satellite IDs.")

    if any(n <= 0 for n in norad_ids):
        raise ValueError("Invalid satellite ID.")

    start = pd.Timestamp(start_time)

    if pd.isna(start) or start.tzinfo is None:
        raise ValueError(
            "Start time must include a timezone."
        )

    if (
        not math.isfinite(duration_hours)
        or duration_hours <= 0
    ):
        raise ValueError("Invalid prediction duration.")

    if (
        not math.isfinite(sample_interval)
        or sample_interval <= 0
    ):
        raise ValueError("Invalid sampling interval.")

    start = start.tz_convert("UTC")

    end = start + pd.Timedelta(
        hours=duration_hours
    )

    return start, end


# --------------------------------------------------
# DATASET RECONCILIATION
# --------------------------------------------------

def reconcile_outputs(
    positions,
    passes,
    samples,
    summary,
    norad_ids
):

    if len(positions) != len(norad_ids):
        raise ValueError(
            "Satellite position count mismatch."
        )

    if set(positions["NORAD_CAT_ID"]) != set(norad_ids):
        raise ValueError(
            "Satellite coverage mismatch."
        )

    if passes["PASS_ID"].duplicated().any():
        raise ValueError("Duplicate pass IDs.")

    if len(summary) != len(passes):
        raise ValueError(
            "Communication summary count mismatch."
        )

    if set(summary["PASS_ID"]) != set(passes["PASS_ID"]):
        raise ValueError(
            "Communication summary coverage mismatch."
        )

    if int(summary["TOTAL_SAMPLES"].sum()) != len(samples):
        raise ValueError(
            "Communication sample count mismatch."
        )

    if not passes.empty:

        validate_communication_data(
            samples,
            passes["PASS_ID"]
        )

        actual_counts = samples.groupby(
            "PASS_ID"
        ).size()

        reported_counts = summary.set_index(
            "PASS_ID"
        )["TOTAL_SAMPLES"]

        if actual_counts.to_dict() != reported_counts.to_dict():
            raise ValueError(
                "Per-pass sample count mismatch."
            )

    elif not samples.empty:

        raise ValueError(
            "Samples exist without predicted passes."
        )

    print("\nGold reconciliation checks: PASS")


# --------------------------------------------------
# MAIN GOLD PIPELINE
# --------------------------------------------------

def run_gold_pipeline(
    silver_file,
    norad_ids,
    start_time,
    duration_hours=24,
    sample_interval=10,
    station_config=STATION_CONFIG
):

    run_id = generate_run_id()

    started_at = datetime.now(timezone.utc)

    start, end = validate_parameters(
        norad_ids,
        start_time,
        duration_hours,
        sample_interval
    )

    silver_file = Path(silver_file)
    station_config = Path(station_config)

    source_checksum = calculate_checksum(
        silver_file
    )

    station_checksum = calculate_checksum(
        station_config
    )

    stations = load_ground_stations(
        station_config
    )

    positions = []
    all_passes = []
    sample_frames = []
    coverage = []

    print("=" * 60)
    print("ORBITLINK - INTEGRATED GOLD PIPELINE")
    print("=" * 60)

    print(f"\nRun ID: {run_id}")
    print(f"Satellites: {norad_ids}")
    print(f"Ground stations: {len(stations)}")
    print(f"Start: {start.isoformat()}")
    print(f"End: {end.isoformat()}")
    print(f"Sampling interval: {sample_interval} seconds")

    for norad_id in norad_ids:

        record = load_satellite_record(
            silver_file,
            norad_id
        )

        ingestion_time = pd.to_datetime(
            record["INGESTION_TIMESTAMP"],
            utc=True
        )

        if pd.isna(ingestion_time):
            raise ValueError(
                "Invalid ingestion timestamp."
            )

        if start < ingestion_time:
            raise ValueError(
                "Prediction start precedes source ingestion."
            )

        satellite = build_satellite(record)

        position = propagate_satellite(
            record,
            start
        )

        positions.append(position)

        print(f"\nSatellite: {record['OBJECT_NAME']}")

        for station in stations:

            passes = predict_passes(
                record,
                station,
                start,
                end
            )

            all_passes.extend(passes)

            print(
                f"{station['station_id']} | "
                f"Complete passes: {len(passes)}"
            )

            coverage.append({
                "norad_cat_id": norad_id,
                "station_id": station["station_id"],
                "complete_passes": len(passes)
            })

            for pass_record in passes:

                samples = analyze_pass(
                    pass_record,
                    satellite,
                    station,
                    interval_seconds=sample_interval
                )

                sample_frames.append(samples)

    positions_df = pd.DataFrame(positions)

    passes_df = pd.DataFrame(
        all_passes,
        columns=PASS_COLUMNS
    )

    passes_df = passes_df.sort_values(
        ["NORAD_CAT_ID", "STATION_ID", "AOS_TIMESTAMP"]
    )

    if sample_frames:

        samples_df = pd.concat(
            sample_frames,
            ignore_index=True
        )

        samples_df = samples_df.sort_values(
            [
                "NORAD_CAT_ID",
                "STATION_ID",
                "PASS_ID",
                "SAMPLE_TIMESTAMP"
            ]
        )

        summary_df = build_communication_summary(
            samples_df
        )

    else:

        samples_df = pd.DataFrame(
            columns=SAMPLE_COLUMNS
        )

        summary_df = pd.DataFrame(
            columns=SUMMARY_COLUMNS
        )

    reconcile_outputs(
        positions_df,
        passes_df,
        samples_df,
        summary_df,
        norad_ids
    )

    if calculate_checksum(silver_file) != source_checksum:
        raise RuntimeError(
            "Silver source changed during processing."
        )

    if calculate_checksum(station_config) != station_checksum:
        raise RuntimeError(
            "Station configuration changed during processing."
        )

    # ----------------------------------------------
    # PUBLISH A COMPLETE RUN
    # ----------------------------------------------

    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=".staging-",
            dir=RUNS_DIR
        )
    )

    output_dir = RUNS_DIR / run_id

    datasets = {
        "satellite_positions.csv": positions_df,
        "satellite_passes.csv": passes_df,
        "communication_samples.csv": samples_df,
        "communication_summary.csv": summary_df
    }

    try:

        output_metadata = {}

        for filename, dataframe in datasets.items():

            output_file = staging_dir / filename

            dataframe.to_csv(
                output_file,
                index=False
            )

            output_metadata[filename] = {
                "records": len(dataframe),
                "sha256": calculate_checksum(output_file)
            }

        completed_at = datetime.now(timezone.utc)

        manifest = {
            "run_id": run_id,
            "pipeline": "orbitlink_gold",
            "status": "SUCCESS",

            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),

            "duration_seconds": (
                completed_at - started_at
            ).total_seconds(),

            "source_file": silver_file.name,
            "source_sha256": source_checksum,

            "source_batch_ids": sorted(
                positions_df["SOURCE_BATCH_ID"]
                .unique()
                .tolist()
            ),

            "station_config_sha256": station_checksum,
            "ground_stations": stations,

            "satellite_ids": norad_ids,

            "prediction_start": start.isoformat(),
            "prediction_end": end.isoformat(),

            "sample_interval_seconds": sample_interval,

            "propagation_model": "SGP4",
            "position_reference_frame": "GCRS",

            "total_satellites": len(positions_df),
            "total_ground_stations": len(stations),
            "total_complete_passes": len(passes_df),
            "total_communication_samples": len(samples_df),

            "station_coverage": coverage,
            "outputs": output_metadata
        }

        manifest_file = (
            staging_dir / "run_manifest.json"
        )

        with open(
            manifest_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4
            )

        staging_dir.rename(output_dir)

    except Exception:

        shutil.rmtree(
            staging_dir,
            ignore_errors=True
        )

        raise

    print("\n--- Gold Pipeline Summary ---")

    print(f"Satellite positions: {len(positions_df)}")
    print(f"Complete passes: {len(passes_df)}")
    print(f"Communication samples: {len(samples_df)}")
    print(f"Pass summaries: {len(summary_df)}")
    print(f"Ground stations: {len(stations)}")

    print(
        f"Execution duration: "
        f"{manifest['duration_seconds']:.3f} seconds"
    )

    print(f"\nOutput directory: {output_dir}")

    for filename, details in output_metadata.items():

        print(
            f"{filename}: "
            f"{details['records']} records"
        )

    print("run_manifest.json: CREATED")

    print("\nGold pipeline: SUCCESS")

    return output_dir


# --------------------------------------------------
# COMMAND LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="OrbitLink integrated Gold pipeline"
    )

    parser.add_argument(
        "--silver-file",
        type=Path,
        default=DEFAULT_SILVER_FILE
    )

    parser.add_argument(
        "--satellites",
        nargs="+",
        type=int,
        default=[25544]
    )

    parser.add_argument(
        "--start",
        default="2026-11-30T15:00:00Z"
    )

    parser.add_argument(
        "--hours",
        type=float,
        default=24
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=10
    )

    parser.add_argument(
        "--station-config",
        type=Path,
        default=STATION_CONFIG
    )

    args = parser.parse_args()

    run_gold_pipeline(
        silver_file=args.silver_file,
        norad_ids=args.satellites,
        start_time=args.start,
        duration_hours=args.hours,
        sample_interval=args.interval,
        station_config=args.station_config
    )


if __name__ == "__main__":
    main()