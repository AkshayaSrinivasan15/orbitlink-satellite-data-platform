"""Verify the archived OrbitLink experiment using the Python standard library.

This checks the supplied run's integrity, not the accuracy of orbital predictions
or the contents of the earlier run (which is not included in this repository).
Run from any directory: python docs/verify_research.py
"""
from pathlib import Path
import csv
import hashlib
import json

DEFAULT = Path(__file__).resolve().parent / "research" / "20261224T054610901839Z"


def verify(directory=DEFAULT):
    directory = Path(directory)
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    checks = manifest["outputs"]
    csv_files = set()
    for name, meta in checks.items():
        if Path(name).name != name:
            raise ValueError(f"Invalid artifact name: {name}")
        path = directory / name
        data = path.read_bytes()
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"Integrity check failed: {name}")
        if name.endswith(".csv"):
            with path.open(encoding="utf-8", newline="") as f:
                count = sum(1 for _ in csv.DictReader(f))
            if count != meta["records"]:
                raise ValueError(f"Row count mismatch: {name}")
            csv_files.add(name)
        print(f"PASS: {name}")

    report = json.loads((directory / "reproducibility_report.json").read_text(encoding="utf-8"))
    comparisons = report["dataset_comparisons"]
    if (report["current_run"] != manifest["run_id"]
            or report["artifact_integrity"] != "PASS"
            or report["computational_reproducibility"] != "PASS"
            or len(comparisons) != len(csv_files)
            or {row["DATASET"] for row in comparisons} != csv_files
            or any(row["STATUS"] != "BYTE_IDENTICAL" for row in comparisons)):
        raise ValueError("Repeatability report does not reconcile with manifest")

    print(f"Current-run artifact integrity: PASS ({len(checks)} files)")
    print(f"Prior repeatability report: {len(csv_files)} CSV datasets marked BYTE_IDENTICAL")
    print("The baseline run is not included; its hashes are not independently rechecked here.")


if __name__ == "__main__":
    verify()
