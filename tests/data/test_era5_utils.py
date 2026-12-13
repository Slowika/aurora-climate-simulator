"""Tests for `data.era5_utils`."""

import pandas as pd

from data import era5_utils


def test_six_hourly_times_cover_whole_months() -> None:
    """Test that partial-month bounds expand to the whole months at 6-hourly cadence."""
    times = era5_utils.six_hourly_times(pd.Timestamp("2020-01-15"), pd.Timestamp("2020-02-10"))
    assert times[0] == pd.Timestamp("2020-01-01 00:00")
    assert times[-1] == pd.Timestamp("2020-02-29 18:00")
    assert len(times) == (31 + 29) * 4
