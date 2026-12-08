
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SILVER_DIR = PROJECT_ROOT / "data" / "silver"


# Orbital element fields used for change detection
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


def compare_snapshots():

    files = sorted(
        SILVER_DIR.glob("satellites_*_validated.csv")
    )

    if len(files) < 2:
        raise ValueError(
            "At least two validated snapshots are required."
        )

    old_file = files[-2]
    new_file = files[-1]

    old = pd.read_csv(old_file)
    new = pd.read_csv(new_file)

    old["EPOCH"] = pd.to_datetime(
        old["EPOCH"],
        utc=True,
        format="ISO8601"
    )

    new["EPOCH"] = pd.to_datetime(
        new["EPOCH"],
        utc=True,
        format="ISO8601"
    )

    print("=" * 60)
    print("ORBITLINK - HISTORICAL SNAPSHOT COMPARISON")
    print("=" * 60)

    print("\nPrevious snapshot:", old_file.name)
    print("Previous records:", len(old))

    print("\nLatest snapshot:", new_file.name)
    print("Latest records:", len(new))

    # ==============================================
    # 1. Compare satellite identities
    # ==============================================

    old_ids = set(old["NORAD_CAT_ID"])
    new_ids = set(new["NORAD_CAT_ID"])

    common_ids = old_ids & new_ids

    new_ids_only = new_ids - old_ids

    absent_ids = old_ids - new_ids

    print("\n--- CATALOG COMPARISON ---")

    print("Common satellite IDs:", len(common_ids))
    print("Newly observed IDs:", len(new_ids_only))
    print("IDs absent from latest:", len(absent_ids))

    print(
        "Net catalog change:",
        len(new) - len(old)
    )

    assert len(old_ids) == (
        len(common_ids) + len(absent_ids)
    )

    assert len(new_ids) == (
        len(common_ids) + len(new_ids_only)
    )

    # ==============================================
    # 2. Join common satellite records
    # ==============================================

    merged = old.merge(
        new,
        on="NORAD_CAT_ID",
        how="inner",
        suffixes=("_OLD", "_NEW"),
        validate="one_to_one"
    )

    # ==============================================
    # 3. Detect orbital element changes
    # ==============================================

    changed = pd.Series(
        False,
        index=merged.index
    )

    print("\n--- FIELD-LEVEL CHANGES ---")

    for column in ORBITAL_COLUMNS:

        old_values = merged[f"{column}_OLD"]
        new_values = merged[f"{column}_NEW"]

        field_changed = old_values.ne(new_values)

        changed |= field_changed

        print(
            f"{column}:",
            int(field_changed.sum())
        )

    changed_count = int(changed.sum())

    unchanged_count = int((~changed).sum())

    print("\n--- ORBITAL VERSION COMPARISON ---")

    print("Changed orbital records:", changed_count)

    print("Unchanged orbital records:", unchanged_count)

    assert len(merged) == (
        changed_count + unchanged_count
    )

    # ==============================================
    # 4. Compare orbital epoch progression
    # ==============================================

    epoch_difference = (
        merged["EPOCH_NEW"] -
        merged["EPOCH_OLD"]
    ).dt.total_seconds() / 86400

    merged["EPOCH_ADVANCE_DAYS"] = epoch_difference

    print("\n--- EPOCH PROGRESSION ---")

    print(
        "Epoch moved forward:",
        int((epoch_difference > 0).sum())
    )

    print(
        "Epoch unchanged:",
        int((epoch_difference == 0).sum())
    )

    print(
        "Epoch moved backward:",
        int((epoch_difference < 0).sum())
    )

    print("\nEpoch difference statistics (days):")

    print(
        epoch_difference.describe(
            percentiles=[0.25, 0.5, 0.75, 0.95]
        ).to_string()
    )

    # ==============================================
    # 5. Display newly observed satellite examples
    # ==============================================

    print("\n--- NEWLY OBSERVED SATELLITE EXAMPLES ---")

    newly_observed = new[
        new["NORAD_CAT_ID"].isin(new_ids_only)
    ]

    print(
        newly_observed[
            ["NORAD_CAT_ID", "OBJECT_NAME", "EPOCH"]
        ].head(10).to_string(index=False)
    )

    # ==============================================
    # 6. Display absent satellite examples
    # ==============================================

    print("\n--- ABSENT SATELLITE EXAMPLES ---")

    absent = old[
        old["NORAD_CAT_ID"].isin(absent_ids)
    ]

    print(
        absent[
            ["NORAD_CAT_ID", "OBJECT_NAME", "EPOCH"]
        ].head(10).to_string(index=False)
    )

    print("\nSnapshot reconciliation: PASS")
    print("Historical comparison completed.")


if __name__ == "__main__":

    compare_snapshots()
