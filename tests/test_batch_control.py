
import hashlib

import pytest

import src.batch_control as bc


BATCH_ID = "satellites_20261130T143456Z"
SOURCE_FILE = BATCH_ID + ".csv"

SOURCE_HASH = "source_hash_v1"
CONFIG_HASH = "config_hash_v1"
CONFIG_VERSION = "1.0"


# ==================================================
# 1. ISOLATED TEST DATABASE
# ==================================================

@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):

    monkeypatch.setattr(
        bc,
        "METADATA_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        bc,
        "DB_PATH",
        tmp_path / "test_control.db"
    )

    bc.initialize_database()


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def start_batch(
    source_hash=SOURCE_HASH,
    config_hash=CONFIG_HASH
):

    bc.mark_running(
        BATCH_ID,
        SOURCE_FILE,
        source_hash,
        config_hash,
        CONFIG_VERSION
    )


def complete_batch():

    start_batch()

    bc.mark_success(
        BATCH_ID,
        100,
        95,
        5
    )


# ==================================================
# 3. NEW BATCH DETECTION
# ==================================================

def test_new_batch():

    decision, reason = bc.should_process(
        BATCH_ID,
        SOURCE_HASH,
        CONFIG_HASH
    )

    assert decision is True
    assert reason == "NEW_BATCH"


# ==================================================
# 4. RUNNING STATUS
# ==================================================

def test_mark_running():

    start_batch()

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "RUNNING"
    assert batch["attempt_count"] == 1
    assert batch["completed_at"] is None


# ==================================================
# 5. SUCCESSFUL BATCH
# ==================================================

def test_mark_success():

    complete_batch()

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "SUCCESS"

    assert batch["input_records"] == 100
    assert batch["silver_records"] == 95
    assert batch["quarantine_records"] == 5

    assert batch["completed_at"] is not None
    assert batch["error_message"] is None


# ==================================================
# 6. IDEMPOTENT BATCH SKIPPING
# ==================================================

def test_successful_batch_is_skipped():

    complete_batch()

    decision, reason = bc.should_process(
        BATCH_ID,
        SOURCE_HASH,
        CONFIG_HASH
    )

    assert decision is False
    assert reason == "ALREADY_PROCESSED"

    assert bc.get_batch(
        BATCH_ID
    )["attempt_count"] == 1


# ==================================================
# 7. FAILURE LOGGING
# ==================================================

def test_failed_batch():

    start_batch()

    bc.mark_failed(
        BATCH_ID,
        "Simulated pipeline failure"
    )

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "FAILED"

    assert (
        batch["error_message"]
        == "Simulated pipeline failure"
    )

    assert batch["completed_at"] is not None


# ==================================================
# 8. FAILED BATCH RETRY
# ==================================================

def test_failed_batch_retry():

    start_batch()

    bc.mark_failed(
        BATCH_ID,
        "Simulated network failure"
    )

    decision, reason = bc.should_process(
        BATCH_ID,
        SOURCE_HASH,
        CONFIG_HASH
    )

    assert decision is True
    assert reason == "RETRY_FAILED_BATCH"

    start_batch()

    batch = bc.get_batch(BATCH_ID)

    assert batch["attempt_count"] == 2
    assert batch["status"] == "RUNNING"
    assert batch["error_message"] is None

    bc.mark_success(
        BATCH_ID,
        100,
        100,
        0
    )

    assert bc.get_batch(
        BATCH_ID
    )["status"] == "SUCCESS"


# ==================================================
# 9. INTERRUPTED BATCH RECOVERY
# ==================================================

def test_interrupted_batch_recovery():

    start_batch()

    # Simulate interruption before completion.

    decision, reason = bc.should_process(
        BATCH_ID,
        SOURCE_HASH,
        CONFIG_HASH
    )

    assert decision is True

    assert (
        reason
        == "RECOVER_INTERRUPTED_BATCH"
    )

    start_batch()

    batch = bc.get_batch(BATCH_ID)

    assert batch["attempt_count"] == 2
    assert batch["status"] == "RUNNING"


# ==================================================
# 10. SOURCE CONTENT CHANGE
# ==================================================

def test_changed_source_checksum():

    complete_batch()

    decision, reason = bc.should_process(
        BATCH_ID,
        "source_hash_v2",
        CONFIG_HASH
    )

    assert decision is True

    assert reason == "SOURCE_CONTENT_CHANGED"

    start_batch(
        source_hash="source_hash_v2"
    )

    batch = bc.get_batch(BATCH_ID)

    assert (
        batch["file_checksum"]
        == "source_hash_v2"
    )

    assert batch["attempt_count"] == 2


# ==================================================
# 11. CONFIGURATION CHANGE
# ==================================================

def test_changed_config_checksum():

    complete_batch()

    decision, reason = bc.should_process(
        BATCH_ID,
        SOURCE_HASH,
        "config_hash_v2"
    )

    assert decision is True

    assert (
        reason
        == "VALIDATION_CONFIG_CHANGED"
    )

    start_batch(
        config_hash="config_hash_v2"
    )

    batch = bc.get_batch(BATCH_ID)

    assert (
        batch["config_checksum"]
        == "config_hash_v2"
    )

    assert batch["attempt_count"] == 2


# ==================================================
# 12. INVALID RECORD RECONCILIATION
# ==================================================

def test_invalid_reconciliation():

    start_batch()

    with pytest.raises(
        ValueError,
        match="reconciliation"
    ):

        bc.mark_success(
            BATCH_ID,
            100,
            90,
            5
        )

    assert bc.get_batch(
        BATCH_ID
    )["status"] == "RUNNING"


# ==================================================
# 13. INVALID SUCCESS TRANSITION
# ==================================================

def test_success_without_running_batch():

    with pytest.raises(ValueError):

        bc.mark_success(
            BATCH_ID,
            100,
            100,
            0
        )


# ==================================================
# 14. INVALID FAILURE TRANSITION
# ==================================================

def test_failure_without_running_batch():

    with pytest.raises(ValueError):

        bc.mark_failed(
            BATCH_ID,
            "Invalid transition"
        )


# ==================================================
# 15. CHECKSUM ACCURACY
# ==================================================

def test_checksum_accuracy(tmp_path):

    file_path = tmp_path / "sample.txt"

    content = b"OrbitLink satellite data"

    file_path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    actual = bc.calculate_checksum(
        file_path
    )

    assert actual == expected


# ==================================================
# 16. CHECKSUM CHANGE DETECTION
# ==================================================

def test_checksum_changes_with_content(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_bytes(b"Original content")

    original_hash = bc.calculate_checksum(
        file_path
    )

    file_path.write_bytes(b"Modified content")

    modified_hash = bc.calculate_checksum(
        file_path
    )

    assert original_hash != modified_hash


# ==================================================
# 17. DATABASE INITIALIZATION IDEMPOTENCY
# ==================================================

def test_database_initialization_idempotency():

    complete_batch()

    bc.initialize_database()

    batch = bc.get_batch(BATCH_ID)

    assert batch["status"] == "SUCCESS"
    assert batch["attempt_count"] == 1
