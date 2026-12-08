
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.transform_satellite_data import (
    load_config,
    validate_schema,
    validate_records,
    add_metadata,
    save_outputs
)


# ==================================================
# 1. REUSABLE TEST FIXTURES
# ==================================================

@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def ingestion_time():
    return datetime(
        2026, 11, 30, 14, 34, 56,
        tzinfo=timezone.utc
    )


@pytest.fixture
def valid_record(ingestion_time):

    return {
        "OBJECT_NAME": "TEST-SATELLITE",
        "OBJECT_ID": "2026-001A",
        "EPOCH": (
            ingestion_time - timedelta(hours=12)
        ).isoformat(),
        "MEAN_MOTION": 15.5,
        "ECCENTRICITY": 0.001,
        "INCLINATION": 51.6,
        "RA_OF_ASC_NODE": 120.0,
        "ARG_OF_PERICENTER": 90.0,
        "MEAN_ANOMALY": 180.0,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": 99999,
        "ELEMENT_SET_NO": 100,
        "REV_AT_EPOCH": 500,
        "BSTAR": 0.0001,
        "MEAN_MOTION_DOT": 0.00001,
        "MEAN_MOTION_DDOT": 0.0
    }


# ==================================================
# 2. HELPER FUNCTION
# ==================================================

def validate_single_record(
    record, config, ingestion_time
):

    df = pd.DataFrame([record])

    validated, counts = validate_records(
        df, config, ingestion_time
    )

    return validated.iloc[0]


# ==================================================
# 3. VALID RECORD TEST
# ==================================================

def test_valid_record(
    valid_record, config, ingestion_time
):

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "PASS"
    assert result["DQ_ERRORS"] == ""
    assert result["DQ_WARNINGS"] == ""


# ==================================================
# 4. SCHEMA TESTS
# ==================================================

def test_missing_required_column(
    valid_record, config
):

    del valid_record["INCLINATION"]

    df = pd.DataFrame([valid_record])

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):
        validate_schema(df, config)


def test_empty_dataset(config):

    df = pd.DataFrame(
        columns=config["required_columns"]
    )

    with pytest.raises(
        ValueError,
        match="Bronze dataset is empty"
    ):
        validate_schema(df, config)


# ==================================================
# 5. PARAMETERIZED INVALID RECORD TESTS
# ==================================================

@pytest.mark.parametrize(
    "column,value,expected_error",
    [
        (
            "INCLINATION",
            None,
            "MISSING_INCLINATION"
        ),
        (
            "MEAN_MOTION",
            "invalid",
            "INVALID_NUMERIC_MEAN_MOTION"
        ),
        (
            "MEAN_MOTION",
            np.inf,
            "INFINITE_MEAN_MOTION"
        ),
        (
            "INCLINATION",
            -1,
            "OUT_OF_RANGE_INCLINATION"
        ),
        (
            "INCLINATION",
            181,
            "OUT_OF_RANGE_INCLINATION"
        ),
        (
            "ECCENTRICITY",
            -0.1,
            "OUT_OF_RANGE_ECCENTRICITY"
        ),
        (
            "ECCENTRICITY",
            1,
            "OUT_OF_RANGE_ECCENTRICITY"
        ),
        (
            "MEAN_MOTION",
            0,
            "OUT_OF_RANGE_MEAN_MOTION"
        ),
        (
            "RA_OF_ASC_NODE",
            360,
            "OUT_OF_RANGE_RA_OF_ASC_NODE"
        ),
        (
            "ARG_OF_PERICENTER",
            -10,
            "OUT_OF_RANGE_ARG_OF_PERICENTER"
        ),
        (
            "MEAN_ANOMALY",
            361,
            "OUT_OF_RANGE_MEAN_ANOMALY"
        ),
        (
            "NORAD_CAT_ID",
            -5,
            "OUT_OF_RANGE_NORAD_CAT_ID"
        ),
        (
            "NORAD_CAT_ID",
            123.5,
            "NON_INTEGER_NORAD_CAT_ID"
        ),
        (
            "EPOCH",
            "invalid-date",
            "INVALID_EPOCH"
        )
    ]
)
def test_invalid_records(
    valid_record,
    config,
    ingestion_time,
    column,
    value,
    expected_error
):

    valid_record[column] = value

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "FAIL"

    assert expected_error in result["DQ_ERRORS"]


# ==================================================
# 6. VALID BOUNDARY TESTS
# ==================================================

@pytest.mark.parametrize(
    "column,value",
    [
        ("INCLINATION", 0),
        ("INCLINATION", 180),
        ("ECCENTRICITY", 0),
        ("ECCENTRICITY", 0.999),
        ("RA_OF_ASC_NODE", 0),
        ("RA_OF_ASC_NODE", 359.999),
        ("MEAN_ANOMALY", 0)
    ]
)
def test_valid_boundaries(
    valid_record,
    config,
    ingestion_time,
    column,
    value
):

    valid_record[column] = value

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "PASS"


# ==================================================
# 7. DUPLICATE DETECTION TEST
# ==================================================

def test_duplicate_norad_ids(
    valid_record, config, ingestion_time
):

    df = pd.DataFrame([
        valid_record.copy(),
        valid_record.copy()
    ])

    validated, counts = validate_records(
        df, config, ingestion_time
    )

    assert (validated["DQ_STATUS"] == "FAIL").all()

    assert counts["DUPLICATE_NORAD_CAT_ID"] == 2


# ==================================================
# 8. FRESHNESS WARNING TESTS
# ==================================================

def test_stale_epoch(
    valid_record, config, ingestion_time
):

    valid_record["EPOCH"] = (
        ingestion_time - timedelta(days=10)
    ).isoformat()

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "WARNING"

    assert "STALE_EPOCH_GT_7D" in result["DQ_WARNINGS"]

    assert result["AGE_AT_INGESTION_DAYS"] == 10


def test_future_epoch(
    valid_record, config, ingestion_time
):

    valid_record["EPOCH"] = (
        ingestion_time + timedelta(days=1)
    ).isoformat()

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "WARNING"

    assert "FUTURE_EPOCH" in result["DQ_WARNINGS"]

    assert result["AGE_AT_INGESTION_DAYS"] == -1


def test_exact_freshness_threshold(
    valid_record, config, ingestion_time
):

    valid_record["EPOCH"] = (
        ingestion_time - timedelta(days=7)
    ).isoformat()

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "PASS"


# ==================================================
# 9. MULTIPLE ERRORS AND STATUS PRIORITY
# ==================================================

def test_multiple_errors(
    valid_record, config, ingestion_time
):

    valid_record["INCLINATION"] = 200
    valid_record["ECCENTRICITY"] = 1.5

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "FAIL"

    assert (
        "OUT_OF_RANGE_INCLINATION"
        in result["DQ_ERRORS"]
    )

    assert (
        "OUT_OF_RANGE_ECCENTRICITY"
        in result["DQ_ERRORS"]
    )


def test_failure_overrides_warning(
    valid_record, config, ingestion_time
):

    valid_record["INCLINATION"] = 200

    valid_record["EPOCH"] = (
        ingestion_time - timedelta(days=10)
    ).isoformat()

    result = validate_single_record(
        valid_record, config, ingestion_time
    )

    assert result["DQ_STATUS"] == "FAIL"
    assert result["DQ_ERRORS"] != ""
    assert result["DQ_WARNINGS"] != ""


# ==================================================
# 10. INTEGRATION AND QUARANTINE TEST
# ==================================================

def test_silver_quarantine_reconciliation(
    valid_record,
    config,
    ingestion_time,
    tmp_path,
    monkeypatch
):

    import src.transform_satellite_data as pipeline

    silver_dir = tmp_path / "silver"
    quarantine_dir = tmp_path / "quarantine"

    silver_dir.mkdir()
    quarantine_dir.mkdir()

    monkeypatch.setattr(
        pipeline, "SILVER_DIR", silver_dir
    )

    monkeypatch.setattr(
        pipeline, "QUARANTINE_DIR", quarantine_dir
    )

    # Record 1: PASS
    good = valid_record.copy()

    # Record 2: WARNING
    stale = valid_record.copy()
    stale["NORAD_CAT_ID"] = 99998
    stale["EPOCH"] = (
        ingestion_time - timedelta(days=10)
    ).isoformat()

    # Record 3: FAIL
    bad = valid_record.copy()
    bad["NORAD_CAT_ID"] = 99997
    bad["INCLINATION"] = 250

    raw_df = pd.DataFrame([good, stale, bad])

    validate_schema(raw_df, config)

    validated, counts = validate_records(
        raw_df, config, ingestion_time
    )

    validated = add_metadata(
        validated,
        tmp_path / "satellites_test.csv",
        ingestion_time,
        ingestion_time,
        config
    )

    silver_file, quarantine_file = save_outputs(
        validated,
        raw_df,
        "satellites_test",
        config
    )

    silver = pd.read_csv(silver_file)
    quarantine = pd.read_csv(quarantine_file)

    assert len(silver) == 2
    assert len(quarantine) == 1

    assert len(raw_df) == (
        len(silver) + len(quarantine)
    )

    assert set(silver["DQ_STATUS"]) == {
        "PASS", "WARNING"
    }

    assert quarantine.iloc[0]["DQ_STATUS"] == "FAIL"

    assert quarantine.iloc[0]["INCLINATION"] == 250

    assert (
        "OUT_OF_RANGE_INCLINATION"
        in quarantine.iloc[0]["DQ_ERRORS"]
    )
