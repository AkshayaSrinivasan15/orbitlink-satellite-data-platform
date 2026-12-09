from pathlib import Path
from datetime import datetime, timezone, timedelta

import json
import math
import pandas as pd

from skyfield.api import wgs84

from src.propagate_satellite import (
    SILVER_DIR,
    GOLD_DIR,
    TIMESCALE,
    load_satellite_record,
    build_satellite
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STATION_CONFIG = (
    PROJECT_ROOT / "config" / "ground_stations.json"
)

PASS_COLUMNS = [
    "PASS_ID",
    "NORAD_CAT_ID",
    "OBJECT_NAME",
    "SOURCE_BATCH_ID",
    "ORBITAL_EPOCH",
    "STATION_ID",
    "STATION_NAME",
    "MINIMUM_ELEVATION_DEG",
    "REFERENCE_FREQUENCY_HZ",
    "AOS_TIMESTAMP",
    "MAX_ELEVATION_TIMESTAMP",
    "LOS_TIMESTAMP",
    "CONTACT_DURATION_SECONDS",
    "CONTACT_DURATION_MINUTES",
    "AOS_AZIMUTH_DEG",
    "MAX_ELEVATION_DEG",
    "AZIMUTH_AT_MAX_ELEVATION_DEG",
    "RANGE_AT_MAX_ELEVATION_KM",
    "LOS_AZIMUTH_DEG",
    "PROPAGATION_AGE_AT_AOS_HOURS",
    "PASS_STATUS"
]


# --------------------------------------------------
# LOAD AND VALIDATE GROUND STATIONS
# --------------------------------------------------

def load_ground_stations(config_file=STATION_CONFIG):

    with open(
        config_file,
        "r",
        encoding="utf-8-sig"
    ) as file:

        config = json.load(file)

    stations = config["ground_stations"]

    if not stations:
        raise ValueError("No ground stations configured.")

    station_ids = set()

    for station in stations:

        station_id = station["station_id"]

        if not station_id:
            raise ValueError("Empty station ID.")

        if station_id in station_ids:
            raise ValueError(
                f"Duplicate station ID: {station_id}"
            )

        station_ids.add(station_id)

        latitude = float(station["latitude_deg"])
        longitude = float(station["longitude_deg"])
        altitude = float(station["altitude_m"])

        elevation = float(
            station["minimum_elevation_deg"]
        )

        frequency = float(
            station["reference_frequency_hz"]
        )

        values = [
            latitude,
            longitude,
            altitude,
            elevation,
            frequency
        ]

        if not all(math.isfinite(v) for v in values):
            raise ValueError(
                f"Non-finite station values: {station_id}"
            )

        if not -90 <= latitude <= 90:
            raise ValueError("Invalid station latitude.")

        if not -180 <= longitude <= 180:
            raise ValueError("Invalid station longitude.")

        if not 0 <= elevation < 90:
            raise ValueError(
                "Invalid minimum elevation."
            )

        if frequency <= 0:
            raise ValueError(
                "Reference frequency must be positive."
            )

    return stations


# --------------------------------------------------
# BUILD GROUND STATION MODEL
# --------------------------------------------------

def build_ground_station(station):

    return wgs84.latlon(
        latitude_degrees=station["latitude_deg"],
        longitude_degrees=station["longitude_deg"],
        elevation_m=station["altitude_m"]
    )


# --------------------------------------------------
# CALCULATE OBSERVER-RELATIVE GEOMETRY
# --------------------------------------------------

def calculate_geometry(
    satellite,
    ground_station,
    observation_time
):

    topocentric = (
        satellite - ground_station
    ).at(observation_time)

    if topocentric.message is not None:
        raise RuntimeError(
            f"Propagation failed: {topocentric.message}"
        )

    altitude, azimuth, distance = (
        topocentric.altaz()
    )

    result = {
        "elevation_deg": float(altitude.degrees),
        "azimuth_deg": float(azimuth.degrees),
        "slant_range_km": float(distance.km)
    }

    if not all(
        math.isfinite(v)
        for v in result.values()
    ):
        raise ValueError(
            "Non-finite observation geometry."
        )

    if result["slant_range_km"] <= 0:
        raise ValueError("Invalid slant range.")

    return result


# --------------------------------------------------
# BUILD COMPLETE PASS RECORD
# --------------------------------------------------

def build_pass_record(
    record,
    satellite,
    station,
    ground_station,
    aos,
    culmination,
    los
):

    aos_datetime = aos.utc_datetime()
    peak_datetime = culmination.utc_datetime()
    los_datetime = los.utc_datetime()

    duration = (
        los_datetime - aos_datetime
    ).total_seconds()

    if not aos_datetime <= peak_datetime <= los_datetime:
        raise ValueError("Invalid pass event ordering.")

    if duration <= 0:
        raise ValueError("Invalid contact duration.")

    aos_geometry = calculate_geometry(
        satellite,
        ground_station,
        aos
    )

    peak_geometry = calculate_geometry(
        satellite,
        ground_station,
        culmination
    )

    los_geometry = calculate_geometry(
        satellite,
        ground_station,
        los
    )

    epoch = pd.to_datetime(
        record["EPOCH"],
        utc=True
    )

    age_hours = (
        pd.Timestamp(aos_datetime) - epoch
    ).total_seconds() / 3600

    norad_id = int(record["NORAD_CAT_ID"])

    station_id = station["station_id"]

    timestamp = aos_datetime.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    batch_id = str(record["BATCH_ID"])

    pass_id = (
        f"{norad_id}_{station_id}_"
        f"{timestamp}_{batch_id}"
    )

    return {
        "PASS_ID": pass_id,

        "NORAD_CAT_ID": norad_id,
        "OBJECT_NAME": str(record["OBJECT_NAME"]),
        "SOURCE_BATCH_ID": batch_id,
        "ORBITAL_EPOCH": epoch.isoformat(),

        "STATION_ID": station_id,
        "STATION_NAME": station["station_name"],

        "MINIMUM_ELEVATION_DEG":
            station["minimum_elevation_deg"],

        "REFERENCE_FREQUENCY_HZ":
            station["reference_frequency_hz"],

        "AOS_TIMESTAMP":
            aos_datetime.isoformat(),

        "MAX_ELEVATION_TIMESTAMP":
            peak_datetime.isoformat(),

        "LOS_TIMESTAMP":
            los_datetime.isoformat(),

        "CONTACT_DURATION_SECONDS":
            duration,

        "CONTACT_DURATION_MINUTES":
            duration / 60,

        "AOS_AZIMUTH_DEG":
            aos_geometry["azimuth_deg"],

        "MAX_ELEVATION_DEG":
            peak_geometry["elevation_deg"],

        "AZIMUTH_AT_MAX_ELEVATION_DEG":
            peak_geometry["azimuth_deg"],

        "RANGE_AT_MAX_ELEVATION_KM":
            peak_geometry["slant_range_km"],

        "LOS_AZIMUTH_DEG":
            los_geometry["azimuth_deg"],

        "PROPAGATION_AGE_AT_AOS_HOURS":
            age_hours,

        "PASS_STATUS": "COMPLETE"
    }


# --------------------------------------------------
# PREDICT SATELLITE PASSES
# --------------------------------------------------

def predict_passes(
    record,
    station,
    start_time,
    end_time
):

    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError(
            "Prediction times must include timezones."
        )

    start = start.tz_convert("UTC")
    end = end.tz_convert("UTC")

    if end <= start:
        raise ValueError(
            "End time must be after start time."
        )

    satellite = build_satellite(record)

    ground_station = build_ground_station(
        station
    )

    t0 = TIMESCALE.from_datetime(
        start.to_pydatetime()
    )

    t1 = TIMESCALE.from_datetime(
        end.to_pydatetime()
    )

    event_times, events = satellite.find_events(
        ground_station,
        t0,
        t1,
        altitude_degrees=float(
            station["minimum_elevation_deg"]
        )
    )

    passes = []

    aos = None
    culmination = None
    highest_elevation = -math.inf

    for event_time, event in zip(
        event_times,
        events
    ):

        # Event 0: rises above threshold.

        if event == 0:

            aos = event_time
            culmination = None
            highest_elevation = -math.inf

        # Event 1: maximum elevation candidate.

        elif event == 1 and aos is not None:

            geometry = calculate_geometry(
                satellite,
                ground_station,
                event_time
            )

            elevation = geometry["elevation_deg"]

            if elevation > highest_elevation:

                culmination = event_time
                highest_elevation = elevation

        # Event 2: sets below threshold.

        elif event == 2:

            if aos is not None and culmination is not None:

                pass_record = build_pass_record(
                    record,
                    satellite,
                    station,
                    ground_station,
                    aos,
                    culmination,
                    event_time
                )

                passes.append(pass_record)

            aos = None
            culmination = None
            highest_elevation = -math.inf

    return passes


# --------------------------------------------------
# SAVE GOLD OUTPUT
# --------------------------------------------------

def save_passes(
    passes,
    norad_id,
    batch_id,
    start_time,
    end_time
):

    start_label = pd.Timestamp(
        start_time
    ).tz_convert("UTC").strftime(
        "%Y%m%dT%H%M%SZ"
    )

    end_label = pd.Timestamp(
        end_time
    ).tz_convert("UTC").strftime(
        "%Y%m%dT%H%M%SZ"
    )

    output_file = GOLD_DIR / (
        f"satellite_passes_{norad_id}_"
        f"{start_label}_{end_label}_"
        f"{batch_id}.csv"
    )

    df = pd.DataFrame(
        passes,
        columns=PASS_COLUMNS
    )

    if df["PASS_ID"].duplicated().any():
        raise ValueError("Duplicate pass IDs detected.")

    df = df.sort_values(
        ["STATION_ID", "AOS_TIMESTAMP"]
    )

    temp_file = output_file.with_suffix(".tmp")

    df.to_csv(
        temp_file,
        index=False
    )

    temp_file.replace(output_file)

    return output_file


# --------------------------------------------------
# PRINT PASS SUMMARY
# --------------------------------------------------

def print_pass_summary(passes):

    if not passes:

        print("\nNo complete passes found.")
        return

    df = pd.DataFrame(passes)

    print("\n--- Predicted Contact Windows ---")

    columns = [
        "STATION_ID",
        "AOS_TIMESTAMP",
        "MAX_ELEVATION_TIMESTAMP",
        "LOS_TIMESTAMP",
        "CONTACT_DURATION_MINUTES",
        "MAX_ELEVATION_DEG",
        "RANGE_AT_MAX_ELEVATION_KM"
    ]

    print(
        df[columns].round(3).to_string(
            index=False
        )
    )

    summary = df.groupby(
        "STATION_ID"
    ).agg(
        TOTAL_PASSES=("PASS_ID", "count"),

        TOTAL_CONTACT_MINUTES=(
            "CONTACT_DURATION_MINUTES",
            "sum"
        ),

        AVG_CONTACT_MINUTES=(
            "CONTACT_DURATION_MINUTES",
            "mean"
        ),

        MAX_ELEVATION_DEG=(
            "MAX_ELEVATION_DEG",
            "max"
        )
    )

    print("\n--- Ground Station Summary ---")

    print(summary.round(3).to_string())

    print(
        f"\nTotal complete passes: {len(df)}"
    )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ORBITLINK - SATELLITE PASS PREDICTION")
    print("=" * 60)

    silver_file = SILVER_DIR / (
        "satellites_20261130T143456Z_validated.csv"
    )

    norad_id = 25544

    start_time = datetime(
        2026, 11, 30,
        15, 0, 0,
        tzinfo=timezone.utc
    )

    end_time = start_time + timedelta(hours=24)

    record = load_satellite_record(
        silver_file,
        norad_id
    )

    stations = load_ground_stations()

    print(f"\nSatellite: {record['OBJECT_NAME']}")
    print(f"NORAD ID: {norad_id}")
    print(f"Prediction start: {start_time.isoformat()}")
    print(f"Prediction end: {end_time.isoformat()}")
    print(f"Ground stations: {len(stations)}")

    all_passes = []

    for station in stations:

        print(
            f"\nProcessing: "
            f"{station['station_name']}"
        )

        passes = predict_passes(
            record,
            station,
            start_time,
            end_time
        )

        print(
            f"Complete passes found: {len(passes)}"
        )

        all_passes.extend(passes)

    print_pass_summary(all_passes)

    output_file = save_passes(
        all_passes,
        norad_id,
        str(record["BATCH_ID"]),
        start_time,
        end_time
    )

    print(f"\nGold output: {output_file}")

    print("\nSatellite pass prediction completed.")


if __name__ == "__main__":
    main()