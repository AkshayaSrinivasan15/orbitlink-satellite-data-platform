
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# OrbitLink project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "bronze"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# CelesTrak's public GP data feed for active satellites
SOURCE_URL = (
    "https://celestrak.org/NORAD/elements/gp.php"
    "?GROUP=active&FORMAT=csv"
)


def fetch_satellite_data():
    """Download and preserve raw satellite orbital records."""
    print("OrbitLink: fetching satellite orbital data...")

    try:
        satellites = pd.read_csv(SOURCE_URL)

        if satellites.empty:
            raise ValueError("The source returned no satellite records.")

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_file = DATA_DIR / f"satellites_{timestamp}.csv"

        satellites.to_csv(output_file, index=False)

        print(f"Records downloaded: {len(satellites)}")
        print(f"Columns: {', '.join(satellites.columns)}")
        print(f"Raw data saved to: {output_file}")

    except Exception as error:
        print(f"Satellite data fetch failed: {error}")
        raise


if __name__ == "__main__":
    fetch_satellite_data()
