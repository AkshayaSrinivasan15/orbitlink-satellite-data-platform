from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from skyfield.api import EarthSatellite, load, wgs84
from sgp4.api import Satrec
from sgp4 import omm


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SILVER_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_DIR = PROJECT_ROOT / "data" / "gold"

GOLD_DIR.mkdir(parents=True, exist_ok=True)

TIMESCALE = load.timescale(builtin=True)

OMM_FIELDS = [
    "OBJECT_NAME",
    "OBJECT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "NORAD_CAT_ID",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT"
]


# --------------------------------------------------
# LOAD VALIDATED SATELLITE DATA
# --------------------------------------------------

def load_satellite_record(silver_file, norad_id):

    silver_file = Path(silver_file)

    if not silver_file.is_file():
        raise FileNotFoundError(
            f"Silver file not found: {silver_file}"
        )

    df = pd.read_csv(silver_file)

    records = df.loc[
        df["NORAD_CAT_ID"] == norad_id
    ]

    if records.empty:
        raise ValueError(
            f"Satellite {norad_id} not found."
        )

    if len(records) != 1:
        raise ValueError(
            f"Duplicate records for satellite {norad_id}."
        )

    record = records.iloc[0]

    if record["DQ_STATUS"] not in ["PASS", "WARNING"]:
        raise ValueError(
            "Satellite record failed data quality checks."
        )

    return record


# --------------------------------------------------
# INITIALIZE SGP4 SATELLITE MODEL
# --------------------------------------------------

def build_satellite(record):

    fields = {
        column: str(record[column])
        for column in OMM_FIELDS
    }

    epoch = pd.to_datetime(
        record["EPOCH"],
        utc=True
    )

    fields["EPOCH"] = epoch.strftime(
        "%Y-%m-%dT%H:%M:%S.%f"
    )

    integer_fields = [
        "NORAD_CAT_ID",
        "EPHEMERIS_TYPE",
        "ELEMENT_SET_NO",
        "REV_AT_EPOCH"
    ]

    for column in integer_fields:
        fields[column] = str(int(record[column]))

    satellite_model = Satrec()

    omm.initialize(
        satellite_model,
        fields
    )

    satellite = EarthSatellite.from_satrec(
        satellite_model,
        TIMESCALE
    )

    satellite.name = str(record["OBJECT_NAME"])

    return satellite


# --------------------------------------------------
# PROPAGATE SATELLITE TO TARGET TIME
# --------------------------------------------------

def propagate_satellite(record, target_time):

    target_timestamp = pd.Timestamp(target_time)

    if target_timestamp.tzinfo is None:
        raise ValueError(
            "Target timestamp must include a timezone."
        )

    target_timestamp = target_timestamp.tz_convert(
        "UTC"
    )

    satellite = build_satellite(record)

    skyfield_time = TIMESCALE.from_datetime(
        target_timestamp.to_pydatetime()
    )

    geocentric = satellite.at(skyfield_time)

    # Reject SGP4 propagation errors.

    if geocentric.message is not None:
        raise RuntimeError(
            f"SGP4 propagation failed: "
            f"{geocentric.message}"
        )

    # Position in kilometers, GCRS frame.

    position = np.asarray(
        geocentric.position.km,
        dtype=float
    )

    # Velocity in kilometers per second, GCRS frame.

    velocity = np.asarray(
        geocentric.velocity.km_per_s,
        dtype=float
    )

    if not np.isfinite(position).all():
        raise ValueError(
            "Non-finite position coordinates."
        )

    if not np.isfinite(velocity).all():
        raise ValueError(
            "Non-finite velocity coordinates."
        )

    # Convert predicted position into geographic
    # latitude, longitude and ellipsoidal altitude.

    geographic = wgs84.geographic_position_of(
        geocentric
    )

    latitude = geographic.latitude.degrees
    longitude = geographic.longitude.degrees
    altitude = geographic.elevation.km

    speed = np.linalg.norm(velocity)

    distance_from_center = np.linalg.norm(position)

    epoch = pd.to_datetime(
        record["EPOCH"],
        utc=True
    )

    propagation_age_hours = (
        target_timestamp - epoch
    ).total_seconds() / 3600

    mean_motion = float(record["MEAN_MOTION"])

    orbital_period_minutes = 1440 / mean_motion

    return {
        "NORAD_CAT_ID": int(record["NORAD_CAT_ID"]),
        "OBJECT_NAME": str(record["OBJECT_NAME"]),
        "SOURCE_BATCH_ID": str(record["BATCH_ID"]),
        "ORBITAL_EPOCH": epoch.isoformat(),
        "PREDICTION_TIMESTAMP":
            target_timestamp.isoformat(),

        "PROPAGATION_AGE_HOURS":
            float(propagation_age_hours),

        "PROPAGATION_MODEL": "SGP4",
        "REFERENCE_FRAME": "GCRS",

        "POSITION_X_KM": float(position[0]),
        "POSITION_Y_KM": float(position[1]),
        "POSITION_Z_KM": float(position[2]),

        "VELOCITY_X_KM_S": float(velocity[0]),
        "VELOCITY_Y_KM_S": float(velocity[1]),
        "VELOCITY_Z_KM_S": float(velocity[2]),

        "ORBITAL_SPEED_KM_S": float(speed),

        "GEOCENTRIC_DISTANCE_KM":
            float(distance_from_center),

        "LATITUDE_DEG": float(latitude),
        "LONGITUDE_DEG": float(longitude),
        "ALTITUDE_KM": float(altitude),

        "APPROX_ORBITAL_PERIOD_MIN":
            float(orbital_period_minutes),

        "PROPAGATION_STATUS": "SUCCESS"
    }


# --------------------------------------------------
# SAVE GOLD OUTPUT
# --------------------------------------------------

def save_prediction(result):

    norad_id = result["NORAD_CAT_ID"]

    timestamp = pd.Timestamp(
        result["PREDICTION_TIMESTAMP"]
    ).strftime("%Y%m%dT%H%M%SZ")

    batch_id = result["SOURCE_BATCH_ID"]

    output_file = GOLD_DIR / (
        f"satellite_position_{norad_id}_"
        f"{timestamp}_{batch_id}.csv"
    )

    temp_file = output_file.with_suffix(".tmp")

    pd.DataFrame([result]).to_csv(
        temp_file,
        index=False
    )

    temp_file.replace(output_file)

    return output_file


# --------------------------------------------------
# DISPLAY PROPAGATION RESULTS
# --------------------------------------------------

def print_prediction(result):

    print("\n" + "=" * 60)
    print("ORBITLINK - SATELLITE PROPAGATION")
    print("=" * 60)

    print(f"\nSatellite: {result['OBJECT_NAME']}")
    print(f"NORAD ID: {result['NORAD_CAT_ID']}")

    print(
        f"Orbital epoch: "
        f"{result['ORBITAL_EPOCH']}"
    )

    print(
        f"Prediction time: "
        f"{result['PREDICTION_TIMESTAMP']}"
    )

    print(
        f"Propagation age: "
        f"{result['PROPAGATION_AGE_HOURS']:.4f} hours"
    )

    print("\n--- Position (GCRS) ---")

    print(f"X: {result['POSITION_X_KM']:.4f} km")
    print(f"Y: {result['POSITION_Y_KM']:.4f} km")
    print(f"Z: {result['POSITION_Z_KM']:.4f} km")

    print("\n--- Velocity (GCRS) ---")

    print(
        f"Vx: {result['VELOCITY_X_KM_S']:.6f} km/s"
    )

    print(
        f"Vy: {result['VELOCITY_Y_KM_S']:.6f} km/s"
    )

    print(
        f"Vz: {result['VELOCITY_Z_KM_S']:.6f} km/s"
    )

    print("\n--- Geographic Position ---")

    print(
        f"Latitude: {result['LATITUDE_DEG']:.6f} deg"
    )

    print(
        f"Longitude: {result['LONGITUDE_DEG']:.6f} deg"
    )

    print(
        f"Altitude: {result['ALTITUDE_KM']:.4f} km"
    )

    print("\n--- Orbital Metrics ---")

    print(
        f"Orbital speed: "
        f"{result['ORBITAL_SPEED_KM_S']:.6f} km/s"
    )

    print(
        f"Distance from Earth's center: "
        f"{result['GEOCENTRIC_DISTANCE_KM']:.4f} km"
    )

    print(
        f"Approximate orbital period: "
        f"{result['APPROX_ORBITAL_PERIOD_MIN']:.4f} min"
    )

    print(
        f"\nPropagation status: "
        f"{result['PROPAGATION_STATUS']}"
    )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    silver_file = SILVER_DIR / (
        "satellites_20261130T143456Z_validated.csv"
    )

    norad_id = 25544

    target_time = datetime(
        2026, 11, 30,
        15, 0, 0,
        tzinfo=timezone.utc
    )

    record = load_satellite_record(
        silver_file,
        norad_id
    )

    result = propagate_satellite(
        record,
        target_time
    )

    print_prediction(result)

    output_file = save_prediction(result)

    print(f"\nGold output: {output_file}")

    print("\nSatellite propagation completed.")


if __name__ == "__main__":
    main()