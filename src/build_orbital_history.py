
from pathlib import Path
from contextlib import closing

import hashlib
import json
import pandas as pd

from src.batch_control import (
    get_connection,
    initialize_database,
    calculate_checksum
)

from src.transform_satellite_data import (
    BRONZE_DIR,
    CONFIG_FILE
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SILVER_DIR = PROJECT_ROOT / "data" / "silver"

HISTORY_DIR = SILVER_DIR / "history"

OBSERVATIONS_FILE = (
    HISTORY_DIR / "satellite_observations.csv"
)

HISTORY_FILE = (
    HISTORY_DIR / "satellite_orbital_history.csv"
)


# ==================================================
# 2. ORBITAL CHANGE DETECTION COLUMNS
# ==================================================

ORBITAL_COLUMNS = [
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
    "EPHEMERIS_TYPE"
]


# ==================================================
# 3. DISCOVER REGISTERED SUCCESSFUL BATCHES
# ==================================================

def get_successful_batches():

    with closing(get_connection()) as connection:

        rows = connection.execute("""
            SELECT *
            FROM batch_control
            ORDER BY batch_id
        """).fetchall()

    if not rows:
        raise ValueError(
            "No registered batches found."
        )

    batches = [dict(row) for row in rows]

    unsuccessful = [
        batch["batch_id"]
        for batch in batches
        if batch["status"] != "SUCCESS"
    ]

    if unsuccessful:
        raise ValueError(
            f"Unsuccessful batches exist: {unsuccessful}"
        )

    return batches


# ==================================================
# 4. LOAD VALIDATED SNAPSHOTS
# ==================================================

def load_observations():

    batches = get_successful_batches()

    config_checksum = calculate_checksum(
        CONFIG_FILE
    )

    registered_files = {
        batch["source_file"]
        for batch in batches
    }

    discovered_files = {
        file.name
        for file in BRONZE_DIR.glob("satellites_*.csv")
    }

    if registered_files != discovered_files:
        raise ValueError(
            "Bronze inventory differs from registered batches. "
            "Run the incremental pipeline first."
        )

    frames = []

    for batch in batches:

        batch_id = batch["batch_id"]

        bronze_file = (
            BRONZE_DIR / batch["source_file"]
        )

        silver_file = (
            SILVER_DIR / f"{batch_id}_validated.csv"
        )

        if not silver_file.is_file():
            raise FileNotFoundError(silver_file)

        if calculate_checksum(
            bronze_file
        ) != batch["file_checksum"]:

            raise ValueError(
                f"Source content changed: {batch_id}"
            )

        if batch["config_checksum"] != config_checksum:

            raise ValueError(
                f"Outdated validation config: {batch_id}"
            )

        df = pd.read_csv(
            silver_file
            #float_precision="round_trip"
        )

        if len(df) != batch["silver_records"]:

            raise ValueError(
                f"Record count mismatch: {batch_id}"
            )

        if not df["BATCH_ID"].eq(batch_id).all():

            raise ValueError(
                f"Invalid batch metadata: {batch_id}"
            )

        if not df["DQ_STATUS"].isin(
            ["PASS", "WARNING"]
        ).all():

            raise ValueError(
                f"Unexpected DQ status: {batch_id}"
            )

        df["EPOCH"] = pd.to_datetime(
            df["EPOCH"],
            utc=True,
            format="ISO8601"
        )

        df["INGESTION_TIMESTAMP"] = pd.to_datetime(
            df["INGESTION_TIMESTAMP"],
            utc=True,
            format="ISO8601"
        )

        if df["INGESTION_TIMESTAMP"].nunique() != 1:

            raise ValueError(
                f"Invalid ingestion timestamps: {batch_id}"
            )

        print(
            f"Loaded {batch_id}: "
            f"{len(df):,} records"
        )

        frames.append(df)

    observations = pd.concat(
        frames,
        ignore_index=True
    )

    return observations


# ==================================================
# 5. GENERATE ORBITAL HASH
# ==================================================

def generate_orbital_hash(row):

    values = []

    for column in ORBITAL_COLUMNS:

        value = row[column]

        if column == "EPOCH":

            normalized = value.isoformat()

        elif column == "EPHEMERIS_TYPE":

            normalized = int(value)

        else:

            normalized = float(value)

            # Normalize negative zero.
            if normalized == 0:
                normalized = 0.0

        values.append(normalized)

    payload = json.dumps(
        values,
        separators=(",", ":"),
        allow_nan=False
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# ==================================================
# 6. GENERATE UNIQUE VERSION IDENTIFIER
# ==================================================

def generate_version_id(row):

    payload = json.dumps([
        int(row["NORAD_CAT_ID"]),
        row["VALID_FROM"].isoformat(),
        row["ORBITAL_HASH"]
    ])

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# ==================================================
# 7. BUILD SCD TYPE 2 HISTORY
# ==================================================

def build_history(observations):

    observations = observations.copy()

    observations = observations.sort_values(
        [
            "NORAD_CAT_ID",
            "INGESTION_TIMESTAMP"
        ]
    ).reset_index(drop=True)

    if observations.empty:

        raise ValueError(
            "Observation dataset is empty."
        )

    if observations.duplicated(
        subset=[
            "NORAD_CAT_ID",
            "INGESTION_TIMESTAMP"
        ]
    ).any():

        raise ValueError(
            "Duplicate satellite observations detected."
        )

    # Generate fingerprints.
    observations["ORBITAL_HASH"] = (
        observations.apply(
            generate_orbital_hash,
            axis=1
        )
    )

    # Retrieve previous hash for each satellite.
    observations["PREVIOUS_ORBITAL_HASH"] = (
        observations.groupby(
            "NORAD_CAT_ID"
        )["ORBITAL_HASH"].shift(1)
    )

    # Detect new orbital versions.
    observations["IS_NEW_VERSION"] = (
        observations["ORBITAL_HASH"].ne(
            observations["PREVIOUS_ORBITAL_HASH"]
        )
    )

    # Assign sequential version numbers.
    observations["VERSION_NUMBER"] = (
        observations.groupby(
            "NORAD_CAT_ID"
        )["IS_NEW_VERSION"]
        .cumsum()
        .astype("int64")
    )

    version_keys = [
        "NORAD_CAT_ID",
        "VERSION_NUMBER"
    ]

    # Retain the first observation of each version.
    history = observations.loc[
        observations["IS_NEW_VERSION"],
        [
            "NORAD_CAT_ID",
            "OBJECT_NAME",
            "OBJECT_ID",
            *ORBITAL_COLUMNS,
            "ORBITAL_HASH",
            "VERSION_NUMBER",
            "INGESTION_TIMESTAMP",
            "BATCH_ID"
        ]
    ].copy()

    history = history.rename(columns={
        "INGESTION_TIMESTAMP": "VALID_FROM",
        "BATCH_ID": "FIRST_SEEN_BATCH"
    })

    # Aggregate observations for each version.
    version_statistics = (
        observations.groupby(
            version_keys,
            as_index=False
        )
        .agg(
            LAST_SEEN_BATCH=(
                "BATCH_ID", "last"
            ),
            LAST_SEEN_AT=(
                "INGESTION_TIMESTAMP", "last"
            ),
            OBSERVATION_COUNT=(
                "BATCH_ID", "size"
            )
        )
    )

    history = history.merge(
        version_statistics,
        on=version_keys,
        how="left",
        validate="one_to_one"
    )

    history = history.sort_values(
        version_keys
    ).reset_index(drop=True)

    # Close a version when its replacement is observed.
    history["VALID_TO"] = (
        history.groupby(
            "NORAD_CAT_ID"
        )["VALID_FROM"].shift(-1)
    )

    history["IS_CURRENT"] = (
        history["VALID_TO"].isna()
    )

    # Determine latest catalog membership.
    latest_timestamp = (
        observations["INGESTION_TIMESTAMP"].max()
    )

    latest_ids = set(
        observations.loc[
            observations["INGESTION_TIMESTAMP"]
            == latest_timestamp,
            "NORAD_CAT_ID"
        ]
    )

    history["PRESENT_IN_LATEST_SNAPSHOT"] = (
        history["NORAD_CAT_ID"].isin(latest_ids)
    )

    # Generate stable version identifiers.
    history["ORBITAL_VERSION_ID"] = (
        history.apply(
            generate_version_id,
            axis=1
        )
    )

    # Link every observation to its orbital version.
    observations = observations.merge(
        history[
            version_keys + ["ORBITAL_VERSION_ID"]
        ],
        on=version_keys,
        how="left",
        validate="many_to_one"
    )

    observations = observations.drop(
        columns=["PREVIOUS_ORBITAL_HASH"]
    )

    return observations, history


# ==================================================
# 8. VALIDATE HISTORICAL INTEGRITY
# ==================================================

def validate_history(observations, history):

    unique_satellites = (
        observations["NORAD_CAT_ID"].nunique()
    )

    if history["ORBITAL_VERSION_ID"].duplicated().any():

        raise ValueError(
            "Duplicate orbital version IDs."
        )

    if history.duplicated(
        subset=[
            "NORAD_CAT_ID",
            "VERSION_NUMBER"
        ]
    ).any():

        raise ValueError(
            "Duplicate satellite version numbers."
        )

    current = history[
        history["IS_CURRENT"]
    ]

    current_counts = (
        current.groupby("NORAD_CAT_ID").size()
    )

    if (
        len(current_counts) != unique_satellites
        or not current_counts.eq(1).all()
    ):

        raise ValueError(
            "Each satellite must have one current version."
        )

    closed = history[
        ~history["IS_CURRENT"]
    ]

    if (
        closed["VALID_TO"]
        <= closed["VALID_FROM"]
    ).any():

        raise ValueError(
            "Invalid historical intervals."
        )

    if (
        closed["LAST_SEEN_AT"]
        >= closed["VALID_TO"]
    ).any():

        raise ValueError(
            "Observation outside version interval."
        )

    if (
        history["OBSERVATION_COUNT"].sum()
        != len(observations)
    ):

        raise ValueError(
            "Observation reconciliation failed."
        )

    if observations["ORBITAL_VERSION_ID"].isna().any():

        raise ValueError(
            "Observation without a matching version."
        )

    print("\nHistorical integrity checks: PASS")


# ==================================================
# 9. SAVE OUTPUTS
# ==================================================

def save_outputs(observations, history):

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    observations_temp = (
        OBSERVATIONS_FILE.with_suffix(".tmp")
    )

    history_temp = (
        HISTORY_FILE.with_suffix(".tmp")
    )

    observations.to_csv(
        observations_temp,
        index=False
    )

    history.to_csv(
        history_temp,
        index=False
    )

    observations_temp.replace(
        OBSERVATIONS_FILE
    )

    history_temp.replace(
        HISTORY_FILE
    )

    print("\n--- OUTPUT FILES ---")

    print("Observations:", OBSERVATIONS_FILE)

    print("Orbital history:", HISTORY_FILE)


# ==================================================
# 10. EXECUTION SUMMARY
# ==================================================

def print_summary(observations, history):

    current = history[
        history["IS_CURRENT"]
    ]

    print("\n" + "=" * 60)
    print("HISTORICAL VERSIONING SUMMARY")
    print("=" * 60)

    print(
        "Total observations:",
        len(observations)
    )

    print(
        "Unique satellite IDs:",
        observations["NORAD_CAT_ID"].nunique()
    )

    print(
        "Total orbital versions:",
        len(history)
    )

    print(
        "Superseded versions:",
        int((~history["IS_CURRENT"]).sum())
    )

    print(
        "Latest known versions:",
        len(current)
    )

    print(
        "IDs present in latest snapshot:",
        int(
            current[
                "PRESENT_IN_LATEST_SNAPSHOT"
            ].sum()
        )
    )

    print(
        "IDs absent from latest snapshot:",
        int(
            (
                ~current[
                    "PRESENT_IN_LATEST_SNAPSHOT"
                ]
            ).sum()
        )
    )

    print(
        "Repeated unchanged observations:",
        len(observations) - len(history)
    )

    print("\n--- VERSION DISTRIBUTION ---")

    distribution = (
        history.groupby("NORAD_CAT_ID")
        .size()
        .value_counts()
        .sort_index()
    )

    for versions, satellites in distribution.items():

        print(
            f"{versions} version(s): "
            f"{satellites} satellites"
        )

    print("\nHistorical versioning: SUCCESS")


# ==================================================
# 11. MAIN PIPELINE
# ==================================================

def run_history_pipeline():

    print("=" * 60)
    print("ORBITLINK - SCD TYPE 2 ORBITAL HISTORY")
    print("=" * 60)

    initialize_database()

    observations = load_observations()

    observations, history = build_history(
        observations
    )

    validate_history(
        observations,
        history
    )

    save_outputs(
        observations,
        history
    )

    print_summary(
        observations,
        history
    )


if __name__ == "__main__":

    run_history_pipeline()
