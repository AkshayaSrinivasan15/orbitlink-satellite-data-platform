
import pandas as pd
import pytest

from src.build_orbital_history import (
    build_history,
    validate_history
)


# ==================================================
# 1. SYNTHETIC SATELLITE OBSERVATION
# ==================================================

def make_observation(
    satellite_id=25544,
    day=1,
    mean_motion=15.5,
    epoch_day=1
):

    return {
        "NORAD_CAT_ID": satellite_id,
        "OBJECT_NAME": f"SAT-{satellite_id}",
        "OBJECT_ID": "1998-067A",

        "EPOCH": pd.Timestamp(
            f"2026-11-{epoch_day:02d}",
            tz="UTC"
        ),

        "MEAN_MOTION": mean_motion,
        "ECCENTRICITY": 0.0005,
        "INCLINATION": 51.64,
        "RA_OF_ASC_NODE": 120.0,
        "ARG_OF_PERICENTER": 90.0,
        "MEAN_ANOMALY": 45.0,
        "BSTAR": 0.0001,
        "MEAN_MOTION_DOT": 0.00001,
        "MEAN_MOTION_DDOT": 0.0,
        "EPHEMERIS_TYPE": 0,

        "INGESTION_TIMESTAMP": pd.Timestamp(
            f"2026-11-{day:02d}",
            tz="UTC"
        ),

        "BATCH_ID": (
            f"satellites_202611{day:02d}T000000Z"
        )
    }


def run_test_history(records):

    observations = pd.DataFrame(records)

    observations, history = build_history(
        observations
    )

    validate_history(observations, history)

    return observations, history


# ==================================================
# 2. FIRST OBSERVATION
# ==================================================

def test_first_observation():

    observations, history = run_test_history([
        make_observation()
    ])

    assert len(observations) == 1
    assert len(history) == 1

    assert history.iloc[0]["VERSION_NUMBER"] == 1
    assert bool(history.iloc[0]["IS_CURRENT"])
    assert pd.isna(history.iloc[0]["VALID_TO"])


# ==================================================
# 3. UNCHANGED ORBITAL ELEMENTS
# ==================================================

def test_unchanged_orbital_elements():

    observations, history = run_test_history([
        make_observation(day=1),
        make_observation(day=2),
        make_observation(day=3)
    ])

    assert len(observations) == 3
    assert len(history) == 1

    assert history.iloc[0]["OBSERVATION_COUNT"] == 3

    assert observations[
        "ORBITAL_VERSION_ID"
    ].nunique() == 1


# ==================================================
# 4. CHANGED ORBITAL ELEMENTS
# ==================================================

def test_changed_orbital_elements():

    observations, history = run_test_history([
        make_observation(
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            day=2,
            mean_motion=15.6
        )
    ])

    assert len(history) == 2

    assert history[
        "VERSION_NUMBER"
    ].tolist() == [1, 2]

    assert not bool(
        history.iloc[0]["IS_CURRENT"]
    )

    assert bool(
        history.iloc[1]["IS_CURRENT"]
    )

    assert (
        history.iloc[0]["VALID_TO"]
        == history.iloc[1]["VALID_FROM"]
    )


# ==================================================
# 5. EPOCH CHANGE
# ==================================================

def test_epoch_change_creates_version():

    _, history = run_test_history([
        make_observation(
            day=1,
            epoch_day=1
        ),
        make_observation(
            day=2,
            epoch_day=2
        )
    ])

    assert len(history) == 2


# ==================================================
# 6. MULTIPLE CONSECUTIVE CHANGES
# ==================================================

def test_multiple_versions():

    _, history = run_test_history([
        make_observation(
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            day=2,
            mean_motion=15.6
        ),
        make_observation(
            day=3,
            mean_motion=15.7
        )
    ])

    assert len(history) == 3

    assert history[
        "VERSION_NUMBER"
    ].tolist() == [1, 2, 3]

    assert history["IS_CURRENT"].sum() == 1

    assert (
        history.iloc[0]["VALID_TO"]
        == history.iloc[1]["VALID_FROM"]
    )

    assert (
        history.iloc[1]["VALID_TO"]
        == history.iloc[2]["VALID_FROM"]
    )


# ==================================================
# 7. SATELLITE ABSENT FROM LATEST SNAPSHOT
# ==================================================

def test_absent_satellite():

    _, history = run_test_history([
        make_observation(
            satellite_id=25544,
            day=1
        ),
        make_observation(
            satellite_id=12345,
            day=2
        )
    ])

    absent = history[
        history["NORAD_CAT_ID"] == 25544
    ].iloc[0]

    assert bool(absent["IS_CURRENT"])

    assert not bool(
        absent["PRESENT_IN_LATEST_SNAPSHOT"]
    )

    assert pd.isna(absent["VALID_TO"])


# ==================================================
# 8. SATELLITE REAPPEARS UNCHANGED
# ==================================================

def test_reappearing_satellite_unchanged():

    _, history = run_test_history([
        make_observation(
            satellite_id=25544,
            day=1
        ),
        make_observation(
            satellite_id=12345,
            day=2
        ),
        make_observation(
            satellite_id=25544,
            day=3
        )
    ])

    satellite = history[
        history["NORAD_CAT_ID"] == 25544
    ]

    assert len(satellite) == 1

    assert (
        satellite.iloc[0]["OBSERVATION_COUNT"]
        == 2
    )

    assert bool(
        satellite.iloc[0][
            "PRESENT_IN_LATEST_SNAPSHOT"
        ]
    )


# ==================================================
# 9. SATELLITE REAPPEARS WITH CHANGED ORBIT
# ==================================================

def test_reappearing_satellite_changed():

    _, history = run_test_history([
        make_observation(
            satellite_id=25544,
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            satellite_id=12345,
            day=2
        ),
        make_observation(
            satellite_id=25544,
            day=3,
            mean_motion=15.6
        )
    ])

    satellite = history[
        history["NORAD_CAT_ID"] == 25544
    ]

    assert len(satellite) == 2

    assert satellite[
        "VERSION_NUMBER"
    ].tolist() == [1, 2]


# ==================================================
# 10. ORBITAL VERSION REVERSION
# ==================================================

def test_orbital_version_reversion():

    _, history = run_test_history([
        make_observation(
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            day=2,
            mean_motion=15.6
        ),
        make_observation(
            day=3,
            mean_motion=15.5
        )
    ])

    assert len(history) == 3

    assert (
        history.iloc[0]["ORBITAL_HASH"]
        == history.iloc[2]["ORBITAL_HASH"]
    )

    assert (
        history.iloc[0]["ORBITAL_VERSION_ID"]
        != history.iloc[2]["ORBITAL_VERSION_ID"]
    )


# ==================================================
# 11. LATE-ARRIVING OBSERVATION
# ==================================================

def test_late_arriving_observation():

    _, history = run_test_history([
        make_observation(
            day=3,
            mean_motion=15.7
        ),
        make_observation(
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            day=2,
            mean_motion=15.6
        )
    ])

    assert history[
        "VERSION_NUMBER"
    ].tolist() == [1, 2, 3]

    assert history[
        "VALID_FROM"
    ].is_monotonic_increasing

    assert history[
        "MEAN_MOTION"
    ].tolist() == [15.5, 15.6, 15.7]


# ==================================================
# 12. DUPLICATE OBSERVATION
# ==================================================

def test_duplicate_observation_rejected():

    record = make_observation()

    observations = pd.DataFrame([
        record,
        record.copy()
    ])

    with pytest.raises(
        ValueError,
        match="Duplicate satellite observations"
    ):

        build_history(observations)


# ==================================================
# 13. DETERMINISTIC REBUILD
# ==================================================

def test_deterministic_rebuild():

    records = [
        make_observation(
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            day=2,
            mean_motion=15.6
        )
    ]

    observations_1, history_1 = (
        run_test_history(records)
    )

    observations_2, history_2 = (
        run_test_history(records[::-1])
    )

    pd.testing.assert_frame_equal(
        observations_1,
        observations_2
    )

    pd.testing.assert_frame_equal(
        history_1,
        history_2
    )


# ==================================================
# 14. SATELLITE NAME CHANGE
# ==================================================

def test_name_change_does_not_create_version():

    first = make_observation(day=1)
    second = make_observation(day=2)

    second["OBJECT_NAME"] = "RENAMED-SATELLITE"

    observations, history = run_test_history([
        first,
        second
    ])

    assert len(history) == 1

    assert observations[
        "OBJECT_NAME"
    ].nunique() == 2


# ==================================================
# 15. MULTIPLE SATELLITE ISOLATION
# ==================================================

def test_satellite_version_isolation():

    _, history = run_test_history([
        make_observation(
            satellite_id=25544,
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            satellite_id=25544,
            day=2,
            mean_motion=15.6
        ),
        make_observation(
            satellite_id=12345,
            day=1,
            mean_motion=15.5
        ),
        make_observation(
            satellite_id=12345,
            day=2,
            mean_motion=15.5
        )
    ])

    version_counts = history.groupby(
        "NORAD_CAT_ID"
    ).size()

    assert version_counts[25544] == 2
    assert version_counts[12345] == 1

    assert history["IS_CURRENT"].sum() == 2
