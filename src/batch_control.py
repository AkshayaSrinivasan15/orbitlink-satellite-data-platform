
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing

import sqlite3
import hashlib


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "metadata"

DB_PATH = METADATA_DIR / "orbitlink_control.db"


# ==================================================
# 2. UTC TIMESTAMP
# ==================================================

def utc_now():

    return datetime.now(timezone.utc).isoformat()


# ==================================================
# 3. SHA-256 FILE CHECKSUM
# ==================================================

def calculate_checksum(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# ==================================================
# 4. DATABASE CONNECTION
# ==================================================

def get_connection():

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


# ==================================================
# 5. INITIALIZE CONTROL TABLE
# ==================================================

def initialize_database():

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS batch_control (

                    batch_id TEXT PRIMARY KEY,

                    source_file TEXT NOT NULL,

                    file_checksum TEXT NOT NULL,

                    config_checksum TEXT NOT NULL,

                    config_version TEXT NOT NULL,

                    status TEXT NOT NULL
                        CHECK (
                            status IN (
                                'RUNNING',
                                'SUCCESS',
                                'FAILED'
                            )
                        ),

                    attempt_count INTEGER NOT NULL
                        DEFAULT 1,

                    input_records INTEGER,

                    silver_records INTEGER,

                    quarantine_records INTEGER,

                    started_at TEXT NOT NULL,

                    completed_at TEXT,

                    error_message TEXT

                )
            """)

    print("Batch-control database initialized.")
    print("Database location:", DB_PATH)


# ==================================================
# 6. RETRIEVE BATCH INFORMATION
# ==================================================

def get_batch(batch_id):

    with closing(get_connection()) as connection:

        row = connection.execute("""
            SELECT *
            FROM batch_control
            WHERE batch_id = ?
        """, (batch_id,)).fetchone()

    return dict(row) if row else None


# ==================================================
# 7. CHECK WHETHER PROCESSING IS REQUIRED
# ==================================================

def should_process(
    batch_id,
    file_checksum,
    config_checksum
):

    batch = get_batch(batch_id)

    if batch is None:
        return True, "NEW_BATCH"

    if batch["file_checksum"] != file_checksum:
        return True, "SOURCE_CONTENT_CHANGED"

    if batch["config_checksum"] != config_checksum:
        return True, "VALIDATION_CONFIG_CHANGED"

    if batch["status"] == "FAILED":
        return True, "RETRY_FAILED_BATCH"

    if batch["status"] == "RUNNING":
        return True, "RECOVER_INTERRUPTED_BATCH"

    return False, "ALREADY_PROCESSED"


# ==================================================
# 8. REGISTER PROCESSING ATTEMPT
# ==================================================

def mark_running(
    batch_id,
    source_file,
    file_checksum,
    config_checksum,
    config_version
):

    with closing(get_connection()) as connection:

        with connection:

            connection.execute("""
                INSERT INTO batch_control (
                    batch_id,
                    source_file,
                    file_checksum,
                    config_checksum,
                    config_version,
                    status,
                    attempt_count,
                    started_at
                )
                VALUES (?, ?, ?, ?, ?, 'RUNNING', 1, ?)

                ON CONFLICT(batch_id)
                DO UPDATE SET

                    source_file = excluded.source_file,

                    file_checksum = excluded.file_checksum,

                    config_checksum = excluded.config_checksum,

                    config_version = excluded.config_version,

                    status = 'RUNNING',

                    attempt_count =
                        batch_control.attempt_count + 1,

                    started_at = excluded.started_at,

                    completed_at = NULL,

                    input_records = NULL,

                    silver_records = NULL,

                    quarantine_records = NULL,

                    error_message = NULL

            """, (
                batch_id,
                source_file,
                file_checksum,
                config_checksum,
                config_version,
                utc_now()
            ))


# ==================================================
# 9. MARK SUCCESSFUL BATCH
# ==================================================

def mark_success(
    batch_id,
    input_records,
    silver_records,
    quarantine_records
):

    if input_records != (
        silver_records + quarantine_records
    ):
        raise ValueError(
            "Batch record reconciliation failed."
        )

    with closing(get_connection()) as connection:

        with connection:

            cursor = connection.execute("""
                UPDATE batch_control

                SET status = 'SUCCESS',
                    input_records = ?,
                    silver_records = ?,
                    quarantine_records = ?,
                    completed_at = ?,
                    error_message = NULL

                WHERE batch_id = ?
                  AND status = 'RUNNING'

            """, (
                input_records,
                silver_records,
                quarantine_records,
                utc_now(),
                batch_id
            ))

            if cursor.rowcount != 1:
                raise ValueError(
                    "No matching running batch."
                )


# ==================================================
# 10. MARK FAILED BATCH
# ==================================================

def mark_failed(batch_id, error_message):

    with closing(get_connection()) as connection:

        with connection:

            cursor = connection.execute("""
                UPDATE batch_control

                SET status = 'FAILED',
                    completed_at = ?,
                    error_message = ?

                WHERE batch_id = ?
                  AND status = 'RUNNING'

            """, (
                utc_now(),
                str(error_message),
                batch_id
            ))

            if cursor.rowcount != 1:
                raise ValueError(
                    "No matching running batch."
                )


# ==================================================
# 11. DISPLAY CONTROL TABLE
# ==================================================

def display_batches():

    with closing(get_connection()) as connection:

        rows = connection.execute("""
            SELECT
                batch_id,
                status,
                attempt_count,
                input_records,
                silver_records,
                quarantine_records

            FROM batch_control

            ORDER BY batch_id

        """).fetchall()

    if not rows:

        print("No registered batches yet.")

        return

    for row in rows:

        print(dict(row))


# ==================================================
# 12. EXECUTION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    initialize_database()

    display_batches()
