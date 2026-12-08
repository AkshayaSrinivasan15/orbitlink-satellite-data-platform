
import json

import pytest

import src.batch_control as bc
import src.incremental_pipeline as ip


BATCH_ID = "satellites_20261130T143456Z"


# ==================================================
# 1. ISOLATED PIPELINE ENVIRONMENT
# ==================================================

@pytest.fixture
def pipeline_environment(tmp_path, monkeypatch):

    bronze = tmp_path / "bronze"
    silver = tmp_path / "silver"
    quarantine = tmp_path / "quarantine"
    metadata = tmp_path / "metadata"

    for directory in [
        bronze,
        silver,
        quarantine,
        metadata
    ]:
        directory.mkdir()

    config_file = tmp_path / "validation_rules.json"

    config_file.write_text(
        json.dumps({"config_version": "1.0"}),
        encoding="utf-8"
    )

    source_file = bronze / f"{BATCH_ID}.csv"

    source_file.write_text(
        "NORAD_CAT_ID\n25544\n",
        encoding="utf-8"
    )

    monkeypatch.setattr(bc, "METADATA_DIR", metadata)

    monkeypatch.setattr(
        bc,
        "DB_PATH",
        metadata / "test_control.db"
    )

    monkeypatch.setattr(ip, "BRONZE_DIR", bronze)
    monkeypatch.setattr(ip, "SILVER_DIR", silver)
    monkeypatch.setattr(ip, "QUARANTINE_DIR", quarantine)
    monkeypatch.setattr(ip, "CONFIG_FILE", config_file)

    monkeypatch.setattr(
        ip,
        "load_config",
        lambda: json.loads(
            config_file.read_text(encoding="utf-8")
        )
    )

    silver_file = silver / f"{BATCH_ID}_validated.csv"

    quarantine_file = (
        quarantine / f"{BATCH_ID}_rejected.csv"
    )

    calls = []

    def successful_transform(file_path):

        calls.append(file_path)

        silver_file.write_text(
            "NORAD_CAT_ID\n25544\n",
            encoding="utf-8"
        )

        quarantine_file.write_text(
            "NORAD_CAT_ID\n",
            encoding="utf-8"
        )

        return {
            "input_records": 1,
            "silver_records": 1,
            "quarantine_records": 0
        }

    monkeypatch.setattr(
        ip,
        "run_silver_pipeline",
        successful_transform
    )

    return {
        "source_file": source_file,
        "silver_file": silver_file,
        "quarantine_file": quarantine_file,
        "config_file": config_file,
        "transform": successful_transform,
        "calls": calls
    }


# ==================================================
# 2. SUCCESSFUL PIPELINE EXECUTION
# ==================================================

def test_successful_pipeline(pipeline_environment):

    env = pipeline_environment

    assert ip.run_incremental_pipeline() == 0

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "SUCCESS"
    assert batch["attempt_count"] == 1
    assert batch["input_records"] == 1

    assert env["silver_file"].exists()
    assert env["quarantine_file"].exists()

    assert len(env["calls"]) == 1


# ==================================================
# 3. IDEMPOTENT PIPELINE RERUN
# ==================================================

def test_idempotent_pipeline(pipeline_environment):

    env = pipeline_environment

    assert ip.run_incremental_pipeline() == 0
    assert ip.run_incremental_pipeline() == 0

    assert len(env["calls"]) == 1

    assert bc.get_batch(
        BATCH_ID
    )["attempt_count"] == 1


# ==================================================
# 4. FAILURE AND RETRY
# ==================================================

def test_pipeline_failure_and_retry(
    pipeline_environment,
    monkeypatch
):

    env = pipeline_environment

    def failing_transform(file_path):

        raise RuntimeError(
            "Simulated transformation failure"
        )

    monkeypatch.setattr(
        ip,
        "run_silver_pipeline",
        failing_transform
    )

    assert ip.run_incremental_pipeline() == 1

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "FAILED"

    assert (
        batch["error_message"]
        == "Simulated transformation failure"
    )

    monkeypatch.setattr(
        ip,
        "run_silver_pipeline",
        env["transform"]
    )

    assert ip.run_incremental_pipeline() == 0

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "SUCCESS"
    assert batch["attempt_count"] == 2
    assert batch["error_message"] is None


# ==================================================
# 5. INTERRUPTED BATCH RECOVERY
# ==================================================

def test_pipeline_interruption_recovery(
    pipeline_environment
):

    env = pipeline_environment

    bc.initialize_database()

    bc.mark_running(
        BATCH_ID,
        env["source_file"].name,
        bc.calculate_checksum(env["source_file"]),
        bc.calculate_checksum(env["config_file"]),
        "1.0"
    )

    # Simulate a previously interrupted execution.

    assert ip.run_incremental_pipeline() == 0

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "SUCCESS"
    assert batch["attempt_count"] == 2


# ==================================================
# 6. MISSING OUTPUT RECOVERY
# ==================================================

def test_missing_output_recovery(
    pipeline_environment
):

    env = pipeline_environment

    assert ip.run_incremental_pipeline() == 0

    env["silver_file"].unlink()

    assert not env["silver_file"].exists()

    assert ip.run_incremental_pipeline() == 0

    assert env["silver_file"].exists()

    assert len(env["calls"]) == 2

    assert bc.get_batch(
        BATCH_ID
    )["attempt_count"] == 2


# ==================================================
# 7. SOURCE CONTENT CHANGE
# ==================================================

def test_source_change_reprocessing(
    pipeline_environment
):

    env = pipeline_environment

    assert ip.run_incremental_pipeline() == 0

    env["source_file"].write_text(
        "NORAD_CAT_ID\n12345\n",
        encoding="utf-8"
    )

    assert ip.run_incremental_pipeline() == 0

    assert len(env["calls"]) == 2

    assert bc.get_batch(
        BATCH_ID
    )["attempt_count"] == 2


# ==================================================
# 8. CONFIGURATION CHANGE
# ==================================================

def test_config_change_reprocessing(
    pipeline_environment
):

    env = pipeline_environment

    assert ip.run_incremental_pipeline() == 0

    env["config_file"].write_text(
        json.dumps({"config_version": "2.0"}),
        encoding="utf-8"
    )

    assert ip.run_incremental_pipeline() == 0

    batch = bc.get_batch(BATCH_ID)

    assert batch["attempt_count"] == 2
    assert batch["config_version"] == "2.0"

    assert len(env["calls"]) == 2


# ==================================================
# 9. SOURCE CHANGED DURING PROCESSING
# ==================================================

def test_source_changes_during_processing(
    pipeline_environment,
    monkeypatch
):

    env = pipeline_environment

    def changing_transform(file_path):

        result = env["transform"](file_path)

        file_path.write_text(
            "NORAD_CAT_ID\n99999\n",
            encoding="utf-8"
        )

        return result

    monkeypatch.setattr(
        ip,
        "run_silver_pipeline",
        changing_transform
    )

    assert ip.run_incremental_pipeline() == 1

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "FAILED"

    assert (
        "Source changed during processing"
        in batch["error_message"]
    )
