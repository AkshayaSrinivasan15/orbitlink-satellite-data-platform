
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"


# 2. SELECT BRONZE SNAPSHOT

file_path = (
    BRONZE_DIR / "satellites_20261130T143456Z.csv"
)


# 3. EXTRACT INGESTION TIMESTAMP

timestamp_string = file_path.stem.replace(
    "satellites_", ""
)

ingestion_time = datetime.strptime(
    timestamp_string,
    "%Y%m%dT%H%M%SZ"
).replace(tzinfo=timezone.utc)


# 4. LOAD DATA

df = pd.read_csv(file_path)

df["EPOCH"] = pd.to_datetime(
    df["EPOCH"],
    utc=True,
    errors="coerce"
)


# 5. CALCULATE SIGNED AGE

df["AGE_AT_INGESTION_DAYS"] = (
    ingestion_time - df["EPOCH"]
).dt.total_seconds() / 86400


# 6. CLASSIFY EPOCH TIMING

age = df["AGE_AT_INGESTION_DAYS"]

past_mask = age > 0
future_mask = age < 0
current_mask = age == 0
invalid_mask = age.isna()


# 7. GENERATE FRESHNESS REPORT

print("=" * 60)
print("ORBITLINK - SIGNED DATA FRESHNESS REPORT")
print("=" * 60)

print("\nSource file:", file_path.name)
print("Ingestion time:", ingestion_time)
print("Total records:", len(df))

print("\n--- EPOCH CLASSIFICATION ---")

print("Past epochs:", past_mask.sum())
print("Future epochs:", future_mask.sum())
print("Exact ingestion epochs:", current_mask.sum())
print("Invalid epochs:", invalid_mask.sum())

print("\nFuture epoch percentage:",
      round(future_mask.mean() * 100, 2))

print("\n--- AGE DISTRIBUTION (DAYS) ---")

print(
    age.describe(
        percentiles=[
            0.25, 0.50, 0.75,
            0.90, 0.95, 0.99
        ]
    )
)


# 8. ANALYZE OLDER RECORDS

print("\n--- AGE THRESHOLD PROFILING ---")

for days in [1, 3, 7, 14, 30]:

    count = (age > days).sum()

    percentage = round(
        count / len(df) * 100, 2
    )

    print(
        f"Older than {days} days: "
        f"{count} records ({percentage}%)"
    )


# 9. DISPLAY EXTREME RECORDS

display_columns = [
    "OBJECT_NAME",
    "NORAD_CAT_ID",
    "EPOCH",
    "AGE_AT_INGESTION_DAYS"
]

print("\n--- OLDEST 10 RECORDS ---")

print(
    df.loc[past_mask, display_columns]
    .sort_values(
        "AGE_AT_INGESTION_DAYS",
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)

print("\n--- TOP 10 FUTURE EPOCH RECORDS ---")

print(
    df.loc[future_mask, display_columns]
    .sort_values("AGE_AT_INGESTION_DAYS")
    .head(10)
    .to_string(index=False)
)

print("\nFreshness analysis completed!")
