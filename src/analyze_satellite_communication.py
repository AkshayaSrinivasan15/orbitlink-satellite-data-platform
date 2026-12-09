from pathlib import Path

import math
import numpy as np
import pandas as pd

from src.propagate_satellite import (
    SILVER_DIR,
    GOLD_DIR,
    TIMESCALE,
    load_satellite_record,
    build_satellite
)

from src.predict_satellite_passes import (
    load_ground_stations,
    build_ground_station
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SPEED_OF_LIGHT_M_S = 299792458.0

SAMPLE_INTERVAL_SECONDS = 10

SILVER_FILE = SILVER_DIR / (
    "satellites_20261130T143456Z_validated.csv"
)

PASS_FILE = GOLD_DIR / (
    "satellite_passes_25544_"
    "20261130T150000Z_20261201T150000Z_"
    "satellites_20261130T143456Z.csv"
)


# --------------------------------------------------
# DOPPLER SHIFT
# --------------------------------------------------

def calculate_doppler_shift(
    frequency_hz,
    range_rate_km_s
):

    frequency_hz = float(frequency_hz)

    range_rate_m_s = (
        np.asarray(range_rate_km_s, dtype=float)
        * 1000
    )

    if not math.isfinite(frequency_hz):
        raise ValueError("Invalid frequency.")

    if frequency_hz <= 0:
        raise ValueError("Frequency must be positive.")

    if not np.isfinite(range_rate_m_s).all():
        raise ValueError("Invalid range rate.")

    if np.any(
        np.abs(range_rate_m_s) >= SPEED_OF_LIGHT_M_S
    ):
        raise ValueError("Unphysical range rate.")

    doppler_shift_hz = (
        -frequency_hz
        * range_rate_m_s
        / SPEED_OF_LIGHT_M_S
    )

    return doppler_shift_hz


# --------------------------------------------------
# FREE-SPACE PATH LOSS
# --------------------------------------------------

def calculate_fspl(
    frequency_hz,
    distance_km
):

    frequency_hz = float(frequency_hz)

    distance_m = (
        np.asarray(distance_km, dtype=float)
        * 1000
    )

    if not math.isfinite(frequency_hz):
        raise ValueError("Invalid frequency.")

    if frequency_hz <= 0:
        raise ValueError("Frequency must be positive.")

    if not np.isfinite(distance_m).all():
        raise ValueError("Invalid distance.")

    if np.any(distance_m <= 0):
        raise ValueError("Distance must be positive.")

    fspl_db = 20 * np.log10(
        4
        * np.pi
        * distance_m
        * frequency_hz
        / SPEED_OF_LIGHT_M_S
    )

    return fspl_db


# --------------------------------------------------
# GENERATE PASS SAMPLE TIMESTAMPS
# --------------------------------------------------

def generate_sample_times(
    aos,
    peak,
    los,
    interval_seconds=10
):

    if (
        not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("Invalid sampling interval.")

    aos = pd.Timestamp(aos)
    peak = pd.Timestamp(peak)
    los = pd.Timestamp(los)

    if any(
        t.tzinfo is None
        for t in [aos, peak, los]
    ):
        raise ValueError(
            "Pass timestamps must include timezones."
        )

    aos = aos.tz_convert("UTC")
    peak = peak.tz_convert("UTC")
    los = los.tz_convert("UTC")

    if not aos <= peak <= los or aos >= los:
        raise ValueError("Invalid pass timestamps.")

    samples = pd.date_range(
        start=aos,
        end=los,
        freq=pd.Timedelta(
            seconds=interval_seconds
        )
    )

    # Explicitly include maximum elevation and LOS.

    samples = samples.union(
        pd.DatetimeIndex([aos, peak, los])
    )

    return samples.sort_values()


# --------------------------------------------------
# ANALYZE ONE SATELLITE PASS
# --------------------------------------------------

def analyze_pass(
    pass_record,
    satellite,
    station,
    interval_seconds=SAMPLE_INTERVAL_SECONDS
):

    aos = pd.Timestamp(
        pass_record["AOS_TIMESTAMP"]
    )

    peak = pd.Timestamp(
        pass_record["MAX_ELEVATION_TIMESTAMP"]
    )

    los = pd.Timestamp(
        pass_record["LOS_TIMESTAMP"]
    )

    timestamps = generate_sample_times(
        aos,
        peak,
        los,
        interval_seconds
    )

    frequency_hz = float(
        pass_record["REFERENCE_FREQUENCY_HZ"]
    )

    if frequency_hz != float(
        station["reference_frequency_hz"]
    ):
        raise ValueError(
            "Pass and station frequency mismatch."
        )

    if float(
        pass_record["MINIMUM_ELEVATION_DEG"]
    ) != float(station["minimum_elevation_deg"]):
        raise ValueError(
            "Pass and station elevation mismatch."
        )

    ground_station = build_ground_station(
        station
    )

    skyfield_times = TIMESCALE.from_datetimes(
        timestamps.to_pydatetime().tolist()
    )

    topocentric = (
        satellite - ground_station
    ).at(skyfield_times)

    # Vectorized SGP4 error handling.

    messages = topocentric.message

    if messages is not None:

        if isinstance(messages, str):
            messages = [messages]

        errors = [
            str(message)
            for message in messages
            if message
        ]

        if errors:
            raise RuntimeError(
                f"Propagation errors: {errors}"
            )

    elevation, azimuth, distance = (
        topocentric.altaz()
    )

    position = np.asarray(
        topocentric.position.km,
        dtype=float
    )

    velocity = np.asarray(
        topocentric.velocity.km_per_s,
        dtype=float
    )

    if not np.isfinite(position).all():
        raise ValueError("Invalid relative position.")

    if not np.isfinite(velocity).all():
        raise ValueError("Invalid relative velocity.")

    slant_range_km = np.asarray(
        distance.km,
        dtype=float
    )

    if (
        not np.isfinite(slant_range_km).all()
        or np.any(slant_range_km <= 0)
    ):
        raise ValueError("Invalid slant range.")

    # Radial velocity:
    # positive = satellite moving away
    # negative = satellite approaching

    range_rate_km_s = (
        np.sum(position * velocity, axis=0)
        / slant_range_km
    )

    doppler_shift_hz = calculate_doppler_shift(
        frequency_hz,
        range_rate_km_s
    )

    received_frequency_hz = (
        frequency_hz + doppler_shift_hz
    )

    fspl_db = calculate_fspl(
        frequency_hz,
        slant_range_km
    )

    epoch = pd.Timestamp(
        pass_record["ORBITAL_EPOCH"]
    )

    df = pd.DataFrame({

        "PASS_ID": pass_record["PASS_ID"],

        "NORAD_CAT_ID":
            int(pass_record["NORAD_CAT_ID"]),

        "OBJECT_NAME":
            pass_record["OBJECT_NAME"],

        "SOURCE_BATCH_ID":
            pass_record["SOURCE_BATCH_ID"],

        "STATION_ID":
            pass_record["STATION_ID"],

        "ORBITAL_EPOCH":
            epoch.isoformat(),

        "SAMPLE_TIMESTAMP":
            timestamps,

        "SECONDS_SINCE_AOS":
            (timestamps - aos).total_seconds(),

        "PROPAGATION_AGE_HOURS":
            (timestamps - epoch).total_seconds()
            / 3600,

        "IS_AOS":
            timestamps == aos,

        "IS_MAX_ELEVATION":
            timestamps == peak,

        "IS_LOS":
            timestamps == los,

        "ELEVATION_DEG":
            elevation.degrees,

        "AZIMUTH_DEG":
            azimuth.degrees,

        "SLANT_RANGE_KM":
            slant_range_km,

        "RANGE_RATE_KM_S":
            range_rate_km_s,

        "REFERENCE_FREQUENCY_HZ":
            frequency_hz,

        "DOPPLER_SHIFT_HZ":
            doppler_shift_hz,

        "PREDICTED_RECEIVED_FREQUENCY_HZ":
            received_frequency_hz,

        "FREE_SPACE_PATH_LOSS_DB":
            fspl_db

    })

    return df


# --------------------------------------------------
# VALIDATE COMMUNICATION DATASET
# --------------------------------------------------

def validate_communication_data(
    df,
    expected_pass_ids
):

    if df.empty:
        raise ValueError(
            "Communication dataset is empty."
        )

    if df.duplicated(
        subset=["PASS_ID", "SAMPLE_TIMESTAMP"]
    ).any():
        raise ValueError(
            "Duplicate communication samples."
        )

    if set(df["PASS_ID"]) != set(expected_pass_ids):
        raise ValueError(
            "Pass coverage reconciliation failed."
        )

    numeric_columns = [
        "ELEVATION_DEG",
        "AZIMUTH_DEG",
        "SLANT_RANGE_KM",
        "RANGE_RATE_KM_S",
        "DOPPLER_SHIFT_HZ",
        "PREDICTED_RECEIVED_FREQUENCY_HZ",
        "FREE_SPACE_PATH_LOSS_DB"
    ]

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite communication metrics."
        )

    if (df["SLANT_RANGE_KM"] <= 0).any():
        raise ValueError("Invalid slant range.")

    if not df["ELEVATION_DEG"].between(
        -90, 90
    ).all():
        raise ValueError("Invalid elevation.")

    if not (
        (df["AZIMUTH_DEG"] >= 0)
        & (df["AZIMUTH_DEG"] < 360)
    ).all():
        raise ValueError("Invalid azimuth.")

    for pass_id, group in df.groupby("PASS_ID"):

        for column in [
            "IS_AOS",
            "IS_MAX_ELEVATION",
            "IS_LOS"
        ]:

            if group[column].sum() != 1:
                raise ValueError(
                    f"Missing or duplicate event: "
                    f"{pass_id}, {column}"
                )

    print("\nCommunication integrity checks: PASS")


# --------------------------------------------------
# BUILD PER-PASS SUMMARY
# --------------------------------------------------

def build_communication_summary(df):

    summary = df.groupby(
        ["PASS_ID", "STATION_ID"],
        as_index=False
    ).agg(

        TOTAL_SAMPLES=(
            "SAMPLE_TIMESTAMP", "count"
        ),

        MIN_RANGE_KM=(
            "SLANT_RANGE_KM", "min"
        ),

        MAX_RANGE_KM=(
            "SLANT_RANGE_KM", "max"
        ),

        MIN_DOPPLER_HZ=(
            "DOPPLER_SHIFT_HZ", "min"
        ),

        MAX_DOPPLER_HZ=(
            "DOPPLER_SHIFT_HZ", "max"
        ),

        MIN_FSPL_DB=(
            "FREE_SPACE_PATH_LOSS_DB", "min"
        ),

        MAX_FSPL_DB=(
            "FREE_SPACE_PATH_LOSS_DB", "max"
        )

    )

    summary["DOPPLER_SPAN_HZ"] = (
        summary["MAX_DOPPLER_HZ"]
        - summary["MIN_DOPPLER_HZ"]
    )

    return summary


# --------------------------------------------------
# SAVE GOLD DATASETS
# --------------------------------------------------

def save_dataframe(df, output_file):

    temp_file = output_file.with_suffix(".tmp")

    df.to_csv(
        temp_file,
        index=False
    )

    temp_file.replace(output_file)

    return output_file


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ORBITLINK - SATELLITE COMMUNICATION ANALYSIS")
    print("=" * 60)

    passes = pd.read_csv(PASS_FILE)

    if passes.empty:
        raise ValueError("No passes to analyze.")

    if passes["PASS_ID"].duplicated().any():
        raise ValueError("Duplicate input pass IDs.")

    stations = {
        station["station_id"]: station
        for station in load_ground_stations()
    }

    satellite_cache = {}

    frames = []

    print(f"\nInput passes: {len(passes)}")

    print(
        f"Sampling interval: "
        f"{SAMPLE_INTERVAL_SECONDS} seconds"
    )

    for _, pass_record in passes.iterrows():

        norad_id = int(
            pass_record["NORAD_CAT_ID"]
        )

        batch_id = str(
            pass_record["SOURCE_BATCH_ID"]
        )

        station_id = pass_record["STATION_ID"]

        cache_key = (norad_id, batch_id)

        if cache_key not in satellite_cache:

            record = load_satellite_record(
                SILVER_FILE,
                norad_id
            )

            if str(record["BATCH_ID"]) != batch_id:
                raise ValueError(
                    "Orbital source batch mismatch."
                )

            satellite_cache[cache_key] = (
                record,
                build_satellite(record)
            )

        record, satellite = (
            satellite_cache[cache_key]
        )

        if pd.Timestamp(record["EPOCH"]) != (
            pd.Timestamp(pass_record["ORBITAL_EPOCH"])
        ):
            raise ValueError(
                "Orbital epoch mismatch."
            )

        station = stations[station_id]

        samples = analyze_pass(
            pass_record,
            satellite,
            station
        )

        frames.append(samples)

        print(
            f"{station_id} | "
            f"NORAD {norad_id} | "
            f"Samples: {len(samples)}"
        )

    communication = pd.concat(
        frames,
        ignore_index=True
    )

    communication = communication.sort_values(
        ["STATION_ID", "PASS_ID", "SAMPLE_TIMESTAMP"]
    )

    validate_communication_data(
        communication,
        passes["PASS_ID"]
    )

    summary = build_communication_summary(
        communication
    )

    suffix = PASS_FILE.stem.removeprefix(
        "satellite_passes_"
    )

    samples_file = GOLD_DIR / (
        f"communication_samples_{suffix}.csv"
    )

    summary_file = GOLD_DIR / (
        f"communication_summary_{suffix}.csv"
    )

    save_dataframe(
        communication,
        samples_file
    )

    save_dataframe(
        summary,
        summary_file
    )

    print("\n--- Communication Summary ---")

    station_summary = communication.groupby(
        "STATION_ID"
    ).agg(

        TOTAL_SAMPLES=(
            "SAMPLE_TIMESTAMP", "count"
        ),

        MIN_DOPPLER_HZ=(
            "DOPPLER_SHIFT_HZ", "min"
        ),

        MAX_DOPPLER_HZ=(
            "DOPPLER_SHIFT_HZ", "max"
        ),

        MIN_FSPL_DB=(
            "FREE_SPACE_PATH_LOSS_DB", "min"
        ),

        MAX_FSPL_DB=(
            "FREE_SPACE_PATH_LOSS_DB", "max"
        )

    )

    print(
        station_summary.round(3).to_string()
    )

    print(f"\nTotal passes analyzed: {len(summary)}")

    print(
        f"Total communication samples: "
        f"{len(communication)}"
    )

    print(f"\nSamples output: {samples_file}")
    print(f"Summary output: {summary_file}")

    print("\nCommunication analysis: SUCCESS")


if __name__ == "__main__":
    main()