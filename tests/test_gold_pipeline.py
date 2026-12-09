import json

import pandas as pd
import pytest

import src.run_gold_pipeline as gp

from src.batch_control import calculate_checksum


# --------------------------------------------------
# TEST ENVIRONMENT
# --------------------------------------------------

@pytest.fixture
def gold_environment(tmp_path, monkeypatch):

    silver_file = tmp_path / "silver.csv"

    station_config = tmp_path / "ground_stations.json"

    runs_dir = tmp_path / "gold_runs"

    record = {
        "OBJECT_NAME": "TEST ISS",
        "OBJECT_ID": "1998-067A",
        "EPOCH": "2026-11-30T02:29:40.434144Z",

        "MEAN_MOTION": 15.496574,
        "ECCENTRICITY": 0.000743,
        "INCLINATION": 51.6306,
        "RA_OF_ASC_NODE": 198.9932,
        "ARG_OF_PERICENTER": 79.6878,
        "MEAN_ANOMALY": 280.4949,

        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": 25544,
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 59747,

        "BSTAR": 0.000089,
        "MEAN_MOTION_DOT": 0.000046,
        "MEAN_MOTION_DDOT": 0.0,

        "DQ_STATUS": "PASS",
        "BATCH_ID": "test_batch",

        "INGESTION_TIMESTAMP":
            "2026-11-30T14:34:56Z"
    }

    second_record = record.copy()

    second_record["NORAD_CAT_ID"] = 25545
    second_record["OBJECT_NAME"] = "TEST SATELLITE 2"
    second_record["OBJECT_ID"] = "1998-067B"

    pd.DataFrame(
        [record, second_record]
    ).to_csv(
        silver_file,
        index=False
    )

    config = {
        "config_version": "1.0",
        "ground_stations": [
            {
                "station_id": "GS_TEST",
                "station_name": "Test Ground Station",
                "country": "United States",
                "latitude_deg": 42.3601,
                "longitude_deg": -71.0589,
                "altitude_m": 43,
                "minimum_elevation_deg": 10,
                "reference_frequency_hz": 437000000
            }
        ]
    }

    station_config.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        gp,
        "RUNS_DIR",
        runs_dir
    )

    return {
        "silver_file": silver_file,
        "station_config": station_config,
        "runs_dir": runs_dir
    }


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------

def execute_pipeline(environment, **overrides):

    parameters = {
        "silver_file": environment["silver_file"],
        "norad_ids": [25544],
        "start_time": "2026-11-30T15:00:00Z",
        "duration_hours": 24,
        "sample_interval": 10,
        "station_config": environment["station_config"]
    }

    parameters.update(overrides)

    return gp.run_gold_pipeline(**parameters)


def read_manifest(output_dir):

    return json.loads(
        (output_dir / "run_manifest.json").read_text(
            encoding="utf-8"
        )
    )


def assert_no_published_runs(environment):

    runs_dir = environment["runs_dir"]

    if runs_dir.exists():

        assert list(runs_dir.iterdir()) == []


# --------------------------------------------------
# TEST SUCCESSFUL END-TO-END GOLD PROCESSING
# --------------------------------------------------

def test_successful_gold_pipeline(gold_environment):

    output_dir = execute_pipeline(
        gold_environment
    )

    assert output_dir.is_dir()

    expected_files = {
        "satellite_positions.csv",
        "satellite_passes.csv",
        "communication_samples.csv",
        "communication_summary.csv",
        "run_manifest.json"
    }

    assert {
        file.name for file in output_dir.iterdir()
    } == expected_files

    manifest = read_manifest(output_dir)

    assert manifest["status"] == "SUCCESS"
    assert manifest["total_satellites"] == 1
    assert manifest["total_ground_stations"] == 1
    assert manifest["total_complete_passes"] > 0
    assert manifest["total_communication_samples"] > 0

    for filename, metadata in manifest["outputs"].items():

        output_file = output_dir / filename

        df = pd.read_csv(output_file)

        assert len(df) == metadata["records"]

        assert calculate_checksum(output_file) == (
            metadata["sha256"]
        )

    passes = pd.read_csv(
        output_dir / "satellite_passes.csv"
    )

    samples = pd.read_csv(
        output_dir / "communication_samples.csv"
    )

    summary = pd.read_csv(
        output_dir / "communication_summary.csv"
    )

    assert len(passes) == len(summary)

    assert set(passes["PASS_ID"]) == set(
        samples["PASS_ID"]
    )

    assert summary["TOTAL_SAMPLES"].sum() == len(samples)

    assert not samples.duplicated(
        ["PASS_ID", "SAMPLE_TIMESTAMP"]
    ).any()


# --------------------------------------------------
# TEST REPRODUCIBILITY AND RUN ISOLATION
# --------------------------------------------------

def test_reproducible_gold_runs(gold_environment):

    first = execute_pipeline(gold_environment)

    second = execute_pipeline(gold_environment)

    assert first != second

    assert first.is_dir()
    assert second.is_dir()

    first_manifest = read_manifest(first)

    second_manifest = read_manifest(second)

    assert first_manifest["run_id"] != (
        second_manifest["run_id"]
    )

    for filename in first_manifest["outputs"]:

        assert calculate_checksum(first / filename) == (
            calculate_checksum(second / filename)
        )


# --------------------------------------------------
# TEST MULTI-SATELLITE PROCESSING
# --------------------------------------------------

def test_multiple_satellites(gold_environment):

    output_dir = execute_pipeline(
        gold_environment,
        norad_ids=[25544, 25545]
    )

    manifest = read_manifest(output_dir)

    positions = pd.read_csv(
        output_dir / "satellite_positions.csv"
    )

    passes = pd.read_csv(
        output_dir / "satellite_passes.csv"
    )

    assert manifest["total_satellites"] == 2

    assert set(positions["NORAD_CAT_ID"]) == {
        25544, 25545
    }

    assert set(passes["NORAD_CAT_ID"]) == {
        25544, 25545
    }

    assert passes["PASS_ID"].is_unique

    assert len(manifest["station_coverage"]) == 2


# --------------------------------------------------
# TEST EMPTY PASS RESULTS
# --------------------------------------------------

def test_empty_pass_pipeline(gold_environment):

    config_file = gold_environment["station_config"]

    config = json.loads(
        config_file.read_text()
    )

    config["ground_stations"][0]["latitude_deg"] = 90

    config_file.write_text(
        json.dumps(config),
        encoding="utf-8"
    )

    output_dir = execute_pipeline(
        gold_environment
    )

    manifest = read_manifest(output_dir)

    assert manifest["status"] == "SUCCESS"
    assert manifest["total_satellites"] == 1
    assert manifest["total_complete_passes"] == 0
    assert manifest["total_communication_samples"] == 0

    empty_files = [
        "satellite_passes.csv",
        "communication_samples.csv",
        "communication_summary.csv"
    ]

    for filename in empty_files:

        df = pd.read_csv(
            output_dir / filename
        )

        assert df.empty

        assert len(df.columns) > 0


# --------------------------------------------------
# TEST INVALID PARAMETERS
# --------------------------------------------------

@pytest.mark.parametrize(
    "overrides",
    [
        {"norad_ids": []},

        {"norad_ids": [25544, 25544]},

        {"norad_ids": [-1]},

        {"start_time": "2026-11-30 15:00:00"},

        {"duration_hours": 0},

        {"sample_interval": 0}
    ]
)

def test_invalid_pipeline_parameters(
    gold_environment,
    overrides
):

    with pytest.raises(ValueError):

        execute_pipeline(
            gold_environment,
            **overrides
        )

    assert_no_published_runs(gold_environment)


# --------------------------------------------------
# TEST TEMPORAL DATA LEAKAGE PREVENTION
# --------------------------------------------------

def test_prediction_before_ingestion(gold_environment):

    with pytest.raises(
        ValueError,
        match="precedes source ingestion"
    ):

        execute_pipeline(
            gold_environment,
            start_time="2026-11-30T10:00:00Z"
        )

    assert_no_published_runs(gold_environment)


# --------------------------------------------------
# TEST MISSING SATELLITE
# --------------------------------------------------

def test_missing_satellite(gold_environment):

    with pytest.raises(
        ValueError,
        match="not found"
    ):

        execute_pipeline(
            gold_environment,
            norad_ids=[99999]
        )

    assert_no_published_runs(gold_environment)


# --------------------------------------------------
# TEST SOURCE MODIFICATION DURING PROCESSING
# --------------------------------------------------

def test_source_changed_during_processing(
    gold_environment,
    monkeypatch
):

    original_predict = gp.predict_passes

    def modified_predict(*args, **kwargs):

        passes = original_predict(
            *args,
            **kwargs
        )

        with open(
            gold_environment["silver_file"],
            "a",
            encoding="utf-8"
        ) as file:

            file.write("\n")

        return passes

    monkeypatch.setattr(
        gp,
        "predict_passes",
        modified_predict
    )

    with pytest.raises(
        RuntimeError,
        match="Silver source changed"
    ):

        execute_pipeline(gold_environment)

    assert_no_published_runs(gold_environment)


# --------------------------------------------------
# TEST FAILED PUBLICATION AND STAGING CLEANUP
# --------------------------------------------------

def test_failed_publication_cleanup(
    gold_environment,
    monkeypatch
):

    def fail_manifest_write(*args, **kwargs):

        raise OSError(
            "Simulated manifest write failure"
        )

    monkeypatch.setattr(
        gp.json,
        "dump",
        fail_manifest_write
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest write failure"
    ):

        execute_pipeline(gold_environment)

    assert_no_published_runs(gold_environment)