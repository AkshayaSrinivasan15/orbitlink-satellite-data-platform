import numpy as np
import pandas as pd
import pytest

from src.propagate_satellite import (
    TIMESCALE,
    build_satellite,
    propagate_satellite,
    load_satellite_record
)

from src.predict_satellite_passes import (
    build_ground_station,
    calculate_geometry,
    predict_passes
)

from src.analyze_satellite_communication import (
    calculate_doppler_shift,
    calculate_fspl,
    generate_sample_times,
    analyze_pass,
    validate_communication_data,
    build_communication_summary
)


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------

@pytest.fixture
def satellite_record():

    return pd.Series({

        "OBJECT_NAME": "TEST ISS",
        "OBJECT_ID": "1998-067A",

        "EPOCH":
            "2026-11-30T02:29:40.434144Z",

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
    })


@pytest.fixture
def station():

    return {
        "station_id": "GS_TEST",
        "station_name": "Test Ground Station",
        "latitude_deg": 42.3601,
        "longitude_deg": -71.0589,
        "altitude_m": 43,
        "minimum_elevation_deg": 10,
        "reference_frequency_hz": 437000000
    }


@pytest.fixture
def prediction_start():

    return pd.Timestamp(
        "2026-11-30T15:00:00Z"
    )


@pytest.fixture
def predicted_pass(
    satellite_record,
    station,
    prediction_start
):

    passes = predict_passes(
        satellite_record,
        station,
        prediction_start,
        prediction_start + pd.Timedelta(hours=24)
    )

    assert len(passes) > 0

    return passes[0]


@pytest.fixture
def communication_samples(
    satellite_record,
    station,
    predicted_pass
):

    satellite = build_satellite(
        satellite_record
    )

    return analyze_pass(
        predicted_pass,
        satellite,
        station
    )


# --------------------------------------------------
# ORBITAL PROPAGATION TESTS
# --------------------------------------------------

def test_satellite_initialization(
    satellite_record
):

    satellite = build_satellite(
        satellite_record
    )

    assert satellite.model.satnum == 25544


def test_successful_propagation(
    satellite_record,
    prediction_start
):

    result = propagate_satellite(
        satellite_record,
        prediction_start
    )

    assert result["PROPAGATION_STATUS"] == "SUCCESS"
    assert result["REFERENCE_FRAME"] == "GCRS"
    assert result["NORAD_CAT_ID"] == 25544


def test_physical_orbital_ranges(
    satellite_record,
    prediction_start
):

    result = propagate_satellite(
        satellite_record,
        prediction_start
    )

    assert 350 < result["ALTITUDE_KM"] < 500

    assert 7.5 < result["ORBITAL_SPEED_KM_S"] < 7.9

    assert -90 <= result["LATITUDE_DEG"] <= 90

    assert -180 <= result["LONGITUDE_DEG"] <= 180

    assert 90 < result["APPROX_ORBITAL_PERIOD_MIN"] < 95


def test_propagation_age(
    satellite_record,
    prediction_start
):

    result = propagate_satellite(
        satellite_record,
        prediction_start
    )

    assert result["PROPAGATION_AGE_HOURS"] == (
        pytest.approx(12.505435, abs=0.00001)
    )


def test_deterministic_propagation(
    satellite_record,
    prediction_start
):

    first = propagate_satellite(
        satellite_record,
        prediction_start
    )

    second = propagate_satellite(
        satellite_record,
        prediction_start
    )

    assert first == second


def test_reject_naive_prediction_time(
    satellite_record
):

    with pytest.raises(ValueError):

        propagate_satellite(
            satellite_record,
            "2026-11-30 15:00:00"
        )


def test_missing_satellite_record(
    satellite_record,
    tmp_path
):

    file_path = tmp_path / "silver.csv"

    pd.DataFrame(
        [satellite_record]
    ).to_csv(file_path, index=False)

    with pytest.raises(
        ValueError,
        match="not found"
    ):

        load_satellite_record(
            file_path,
            99999
        )


def test_duplicate_satellite_records(
    satellite_record,
    tmp_path
):

    file_path = tmp_path / "silver.csv"

    pd.DataFrame([
        satellite_record,
        satellite_record
    ]).to_csv(file_path, index=False)

    with pytest.raises(
        ValueError,
        match="Duplicate"
    ):

        load_satellite_record(
            file_path,
            25544
        )


# --------------------------------------------------
# PASS PREDICTION TESTS
# --------------------------------------------------

def test_pass_event_ordering(
    predicted_pass
):

    aos = pd.Timestamp(
        predicted_pass["AOS_TIMESTAMP"]
    )

    peak = pd.Timestamp(
        predicted_pass["MAX_ELEVATION_TIMESTAMP"]
    )

    los = pd.Timestamp(
        predicted_pass["LOS_TIMESTAMP"]
    )

    assert aos < peak < los

    assert predicted_pass[
        "CONTACT_DURATION_SECONDS"
    ] == pytest.approx(
        (los - aos).total_seconds()
    )


def test_pass_geometry(
    predicted_pass
):

    assert 10 <= predicted_pass[
        "MAX_ELEVATION_DEG"
    ] <= 90

    assert predicted_pass[
        "RANGE_AT_MAX_ELEVATION_KM"
    ] > 0

    assert 0 <= predicted_pass[
        "AOS_AZIMUTH_DEG"
    ] < 360

    assert 0 <= predicted_pass[
        "LOS_AZIMUTH_DEG"
    ] < 360


def test_pass_elevation_threshold(
    satellite_record,
    station,
    predicted_pass
):

    satellite = build_satellite(
        satellite_record
    )

    ground_station = build_ground_station(
        station
    )

    for column in [
        "AOS_TIMESTAMP",
        "LOS_TIMESTAMP"
    ]:

        timestamp = pd.Timestamp(
            predicted_pass[column]
        )

        observation_time = (
            TIMESCALE.from_datetime(
                timestamp.to_pydatetime()
            )
        )

        geometry = calculate_geometry(
            satellite,
            ground_station,
            observation_time
        )

        assert geometry[
            "elevation_deg"
        ] == pytest.approx(
            10,
            abs=0.25
        )


def test_invalid_prediction_window(
    satellite_record,
    station,
    prediction_start
):

    with pytest.raises(ValueError):

        predict_passes(
            satellite_record,
            station,
            prediction_start,
            prediction_start
        )


def test_no_visible_passes(
    satellite_record,
    station,
    prediction_start
):

    polar_station = station.copy()

    polar_station["latitude_deg"] = 90

    passes = predict_passes(
        satellite_record,
        polar_station,
        prediction_start,
        prediction_start + pd.Timedelta(hours=24)
    )

    assert passes == []


# --------------------------------------------------
# DOPPLER SHIFT TESTS
# --------------------------------------------------

@pytest.mark.parametrize(
    "range_rate, expected",
    [
        (-1.0, 1000.0),
        (0.0, 0.0),
        (1.0, -1000.0)
    ]
)

def test_doppler_reference_values(
    range_rate,
    expected
):

    result = calculate_doppler_shift(
        299792458,
        range_rate
    )

    assert result == pytest.approx(
        expected
    )


def test_vectorized_doppler():

    result = calculate_doppler_shift(
        299792458,
        np.array([-1, 0, 1])
    )

    np.testing.assert_allclose(
        result,
        [1000, 0, -1000]
    )


@pytest.mark.parametrize(
    "frequency",
    [0, -437000000, np.nan, np.inf]
)

def test_invalid_doppler_frequency(
    frequency
):

    with pytest.raises(ValueError):

        calculate_doppler_shift(
            frequency,
            1
        )


def test_unphysical_radial_velocity():

    with pytest.raises(ValueError):

        calculate_doppler_shift(
            437000000,
            300000
        )


# --------------------------------------------------
# FREE-SPACE PATH LOSS TESTS
# --------------------------------------------------

def test_fspl_reference_value():

    result = calculate_fspl(
        1000000000,
        1
    )

    assert result == pytest.approx(
        92.4478,
        abs=0.001
    )


def test_fspl_distance_doubling():

    first = calculate_fspl(
        437000000,
        500
    )

    second = calculate_fspl(
        437000000,
        1000
    )

    assert second - first == pytest.approx(
        6.0206,
        abs=0.001
    )


def test_fspl_frequency_doubling():

    first = calculate_fspl(
        437000000,
        500
    )

    second = calculate_fspl(
        874000000,
        500
    )

    assert second - first == pytest.approx(
        6.0206,
        abs=0.001
    )


@pytest.mark.parametrize(
    "distance",
    [0, -1, np.nan, np.inf]
)

def test_invalid_fspl_distance(
    distance
):

    with pytest.raises(ValueError):

        calculate_fspl(
            437000000,
            distance
        )


# --------------------------------------------------
# SAMPLING TESTS
# --------------------------------------------------

def test_sampling_includes_all_events():

    aos = pd.Timestamp(
        "2026-11-30T15:00:00Z"
    )

    peak = aos + pd.Timedelta(seconds=43)

    los = aos + pd.Timedelta(seconds=95)

    samples = generate_sample_times(
        aos,
        peak,
        los,
        10
    )

    assert aos in samples
    assert peak in samples
    assert los in samples

    assert samples.is_unique

    assert samples.is_monotonic_increasing

    assert len(samples) == 12


def test_invalid_sampling_interval():

    aos = pd.Timestamp(
        "2026-11-30T15:00:00Z"
    )

    with pytest.raises(ValueError):

        generate_sample_times(
            aos,
            aos + pd.Timedelta(seconds=30),
            aos + pd.Timedelta(seconds=60),
            0
        )


# --------------------------------------------------
# COMMUNICATION INTEGRATION TESTS
# --------------------------------------------------

def test_communication_event_coverage(
    communication_samples,
    predicted_pass
):

    df = communication_samples

    validate_communication_data(
        df,
        [predicted_pass["PASS_ID"]]
    )

    assert df["IS_AOS"].sum() == 1

    assert df["IS_MAX_ELEVATION"].sum() == 1

    assert df["IS_LOS"].sum() == 1


def test_doppler_direction(
    communication_samples
):

    df = communication_samples

    aos = df.loc[df["IS_AOS"]].iloc[0]

    los = df.loc[df["IS_LOS"]].iloc[0]

    assert aos["RANGE_RATE_KM_S"] < 0

    assert aos["DOPPLER_SHIFT_HZ"] > 0

    assert los["RANGE_RATE_KM_S"] > 0

    assert los["DOPPLER_SHIFT_HZ"] < 0


def test_received_frequency(
    communication_samples
):

    df = communication_samples

    expected = (
        df["REFERENCE_FREQUENCY_HZ"]
        + df["DOPPLER_SHIFT_HZ"]
    )

    np.testing.assert_allclose(
        df["PREDICTED_RECEIVED_FREQUENCY_HZ"],
        expected,
        rtol=0,
        atol=0.000001
    )


def test_maximum_elevation_consistency(
    communication_samples,
    predicted_pass
):

    peak = communication_samples.loc[
        communication_samples["IS_MAX_ELEVATION"]
    ].iloc[0]

    assert peak[
        "ELEVATION_DEG"
    ] == pytest.approx(
        predicted_pass["MAX_ELEVATION_DEG"],
        abs=0.00001
    )

    assert peak[
        "SLANT_RANGE_KM"
    ] == pytest.approx(
        predicted_pass["RANGE_AT_MAX_ELEVATION_KM"],
        abs=0.001
    )


def test_communication_summary(
    communication_samples
):

    df = communication_samples

    summary = build_communication_summary(
        df
    )

    assert len(summary) == 1

    row = summary.iloc[0]

    assert row["TOTAL_SAMPLES"] == len(df)

    assert row["MIN_RANGE_KM"] == pytest.approx(
        df["SLANT_RANGE_KM"].min()
    )

    assert row["DOPPLER_SPAN_HZ"] == pytest.approx(
        df["DOPPLER_SHIFT_HZ"].max()
        - df["DOPPLER_SHIFT_HZ"].min()
    )


def test_duplicate_communication_samples(
    communication_samples,
    predicted_pass
):

    df = pd.concat(
        [
            communication_samples,
            communication_samples.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(
        ValueError,
        match="Duplicate"
    ):

        validate_communication_data(
            df,
            [predicted_pass["PASS_ID"]]
        )