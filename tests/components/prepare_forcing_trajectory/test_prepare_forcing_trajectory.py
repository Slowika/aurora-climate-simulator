"""Tests for the `prepare_forcing_trajectory` component."""

import pandas as pd
import pytest
import torch

from components.prepare_forcing_trajectory import prepare_forcing_trajectory as prepare

START = pd.Timestamp("2020-01-31 18:00")  # first forced step is 2020-02-01 00:00


@pytest.fixture
def co2() -> pd.DataFrame:
    return pd.DataFrame(
        {"time": pd.to_datetime(["2020-01-01", "2020-02-01"]), "co2_ppm": [410.0, 411.0]}
    )


def sst_series(times: list[str] | pd.DatetimeIndex, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"time": pd.to_datetime(times), "sst_k": values})


def test_co2_only_trajectory_has_a_single_present_channel(co2: pd.DataFrame) -> None:
    actual = prepare.build_trajectory(co2, None, START, num_steps=3)

    assert actual["names"] == ["co2"]
    assert actual["values"].shape == (3, 1)
    assert actual["values"].dtype == torch.float32
    assert actual["values"][:, 0].tolist() == [411.0] * 3
    assert actual["mask"].all()


def test_sst_is_matched_on_exact_step_time(co2: pd.DataFrame) -> None:
    sst = sst_series(pd.date_range("2020-02-01", periods=3, freq="6h"), [290.0, 291.0, 292.0])

    actual = prepare.build_trajectory(co2, sst, START, num_steps=3)

    assert actual["names"] == ["co2", "sst"]
    assert actual["values"][:, 1].tolist() == [290.0, 291.0, 292.0]
    assert actual["mask"].all()


def test_steps_missing_from_the_sst_series_are_masked(co2: pd.DataFrame) -> None:
    sst = sst_series(["2020-02-01 00:00", "2020-02-01 12:00"], [290.0, 292.0])

    actual = prepare.build_trajectory(co2, sst, START, num_steps=3)

    assert actual["mask"][:, 0].all()
    assert actual["mask"][:, 1].tolist() == [True, False, True]
    assert actual["values"][1, 1].item() == 0.0


def test_non_finite_sst_is_masked(co2: pd.DataFrame) -> None:
    sst = sst_series(pd.date_range("2020-02-01", periods=2, freq="6h"), [float("nan"), 290.0])

    actual = prepare.build_trajectory(co2, sst, START, num_steps=2)

    assert actual["mask"][:, 1].tolist() == [False, True]
    assert torch.isfinite(actual["values"]).all()


def test_trajectory_round_trips_with_weights_only_load(co2: pd.DataFrame, tmp_path) -> None:
    sst = sst_series(pd.date_range("2020-02-01", periods=2, freq="6h"), [290.0, 291.0])
    trajectory = prepare.build_trajectory(co2, sst, START, num_steps=2)

    torch.save(trajectory, tmp_path / "t.pt")
    loaded = torch.load(tmp_path / "t.pt", weights_only=True)

    assert loaded["names"] == ["co2", "sst"]
    assert torch.equal(loaded["values"], trajectory["values"])
    assert torch.equal(loaded["mask"], trajectory["mask"])
