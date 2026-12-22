"""Tests for the `prepare_forcing_trajectory` component."""

import math
import sys

import pandas as pd
import pytest
import torch

from components.prepare_forcing_trajectory import prepare_forcing_trajectory as prepare


def test_steps_start_six_hours_after_the_initial_condition() -> None:
    times = prepare.step_times(pd.Timestamp("2020-01-31 18:00"), 3)

    assert times == list(pd.date_range("2020-02-01", periods=3, freq="6h"))


@pytest.fixture
def csvs(tmp_path):
    co2 = tmp_path / "co2.csv"
    pd.DataFrame({"time": ["2020-02-01"], "co2_ppm": [411.0]}).to_csv(co2, index=False)
    sst = tmp_path / "sst.csv"
    pd.DataFrame({"time": ["2020-02-01 00:00", "2020-02-01 12:00"], "sst_k": [290.0, 292.0]}).to_csv(
        sst, index=False
    )
    return co2, sst


def run(monkeypatch, tmp_path, *forcings: str):
    out = tmp_path / "out" / "trajectory.pt"
    args = [arg for value in forcings for arg in ("--forcing", value)]
    monkeypatch.setattr(
        sys,
        "argv",
        ["p", *args, "--start-time", "2020-01-31T18:00", "--num-steps", "3",
         "--forcing-trajectory", str(out)],
    )
    prepare.main()
    return torch.load(out, weights_only=True)


def test_co2_only_trajectory(monkeypatch, tmp_path, csvs) -> None:
    co2, _ = csvs

    trajectory = run(monkeypatch, tmp_path, f"co2={co2}")

    # `log_co2` is included automatically alongside `co2` (same series, no separate --forcing).
    assert trajectory["names"] == ["co2", "log_co2"]
    assert trajectory["values"][:, 0].tolist() == [411.0] * 3
    assert trajectory["values"][:, 1].tolist() == pytest.approx([math.log(411.0)] * 3)
    assert trajectory["mask"].all()


def test_sst_is_added_as_a_masked_column(monkeypatch, tmp_path, csvs) -> None:
    co2, sst = csvs

    trajectory = run(monkeypatch, tmp_path, f"co2={co2}", f"sst={sst}")

    assert trajectory["names"] == ["co2", "sst", "log_co2"]
    assert trajectory["mask"][:, 1].tolist() == [True, False, True]


def test_a_forcing_is_required(monkeypatch, tmp_path) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, tmp_path)
