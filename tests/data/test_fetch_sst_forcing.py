"""Tests for `data.fetch_sst_forcing`."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from data import fetch_sst_forcing


def make_source(values: np.ndarray, lat: list[float], times: pd.DatetimeIndex) -> xr.Dataset:
    """Create a minimal ERA5-like dataset with SST on a (time, latitude, longitude) grid."""
    return xr.Dataset(
        {
            fetch_sst_forcing.SST_VARIABLE: (
                ("time", "latitude", "longitude"),
                values.astype("f4"),
            )
        },
        coords={"time": times, "latitude": lat, "longitude": [0.0, 180.0]},
    )


def test_six_hourly_times_cover_whole_months() -> None:
    """Test that partial-month bounds expand to the whole months at 6-hourly cadence."""
    times = fetch_sst_forcing.six_hourly_times(
        pd.Timestamp("2020-01-15"), pd.Timestamp("2020-02-10")
    )
    assert times[0] == pd.Timestamp("2020-01-01 00:00")
    assert times[-1] == pd.Timestamp("2020-02-29 18:00")
    assert len(times) == (31 + 29) * 4


def test_ocean_mean_is_latitude_weighted_and_skips_land() -> None:
    """Test that NaN (land) cells are excluded and rows are weighted by cos(latitude)."""
    times = pd.date_range("2020-01-01", periods=1, freq="6h")
    values = np.array([[[280.0, np.nan], [300.0, 300.0]]])
    ds = make_source(values, lat=[0.0, 60.0], times=times)

    actual = fetch_sst_forcing.ocean_mean_sst(ds, times)

    # Equator contributes one ocean cell (weight 1); 60N contributes two (weight 0.5 each).
    expected = (280.0 * 1.0 + 300.0 * 0.5 + 300.0 * 0.5) / (1.0 + 0.5 + 0.5)
    assert list(actual.columns) == ["time", "sst_k"]
    assert actual["sst_k"].iloc[0] == pytest.approx(expected, rel=1e-5)


def test_steps_without_ocean_data_are_dropped() -> None:
    """Test that steps with no finite SST are omitted rather than written as NaN."""
    times = pd.date_range("2020-01-01", periods=2, freq="6h")
    values = np.stack([np.full((1, 2), 290.0), np.full((1, 2), np.nan)])
    ds = make_source(values, lat=[0.0], times=times)

    actual = fetch_sst_forcing.ocean_mean_sst(ds, times)

    assert list(actual["time"]) == [times[0]]
    assert actual["sst_k"].iloc[0] == pytest.approx(290.0)


def test_only_requested_times_are_selected() -> None:
    """Test that hourly source data is subsampled to the requested 6-hourly times."""
    hourly = pd.date_range("2020-01-01", periods=12, freq="h")
    values = np.arange(12, dtype=float).reshape(12, 1, 1) + np.zeros((12, 1, 2)) + 280.0
    ds = make_source(values, lat=[0.0], times=hourly)

    requested = hourly[::6]
    actual = fetch_sst_forcing.ocean_mean_sst(ds, requested)

    assert list(actual["time"]) == list(requested)
    assert actual["sst_k"].tolist() == pytest.approx([280.0, 286.0])
