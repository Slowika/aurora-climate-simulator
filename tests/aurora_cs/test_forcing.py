"""Tests for `aurora_cs.forcing`."""

import argparse

import pandas as pd
import pytest
import torch

from aurora_cs import forcing

START = pd.Timestamp("2020-02-01 00:00")


def six_hourly(count: int) -> list[pd.Timestamp]:
    return list(pd.date_range(START, periods=count, freq="6h"))


@pytest.fixture
def co2() -> pd.DataFrame:
    return pd.DataFrame(
        {"time": pd.to_datetime(["2020-01-01", "2020-02-01"]), "co2_ppm": [410.0, 411.0]}
    )


def sst_series(times: list[str] | pd.DatetimeIndex, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"time": pd.to_datetime(times), "sst_k": values})


def test_model_config_follows_the_requested_order() -> None:
    config = forcing.model_config(["sst", "co2"])

    assert config == {
        "forcing_names": ("sst", "co2"),
        "forcing_mean": (forcing.FORCINGS["sst"].mean, forcing.FORCINGS["co2"].mean),
        "forcing_scale": (forcing.FORCINGS["sst"].scale, forcing.FORCINGS["co2"].scale),
    }


@pytest.mark.parametrize(
    ("name", "values"), [("co2", (350.0, 430.0, 1000.0)), ("sst", (286.0, 291.0, 296.0))]
)
def test_each_forcing_is_standardised_to_unit_scale(name: str, values: tuple[float, ...]) -> None:
    config = forcing.model_config([name])

    for value in values:
        assert abs((value - config["forcing_mean"][0]) / config["forcing_scale"][0]) < 10
    assert config["forcing_scale"][0] > 1


def test_unknown_forcings_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown forcing 'wind'"):
        forcing.model_config(["wind"])


def test_metric_name_falls_back_for_unregistered_forcings() -> None:
    assert forcing.metric_name("co2") == "forcing_co2_ppm"
    assert forcing.metric_name("wind") == "forcing_wind"


def test_co2_repeats_a_months_value_across_its_steps(co2: pd.DataFrame) -> None:
    actual = forcing.build_trajectory({"co2": co2}, six_hourly(3))

    assert actual["names"] == ["co2"]
    assert actual["values"].shape == (3, 1)
    assert actual["values"].dtype == torch.float32
    assert actual["values"][:, 0].tolist() == [411.0] * 3
    assert actual["mask"].all()


def test_a_month_outside_the_co2_series_is_masked_not_approximated(co2: pd.DataFrame) -> None:
    actual = forcing.build_trajectory({"co2": co2}, [pd.Timestamp("2020-03-01")])

    assert actual["mask"].tolist() == [[False]]
    assert actual["values"].tolist() == [[0.0]]


def test_sst_is_matched_on_exact_step_time(co2: pd.DataFrame) -> None:
    sst = sst_series(pd.date_range(START, periods=3, freq="6h"), [290.0, 291.0, 292.0])

    actual = forcing.build_trajectory({"co2": co2, "sst": sst}, six_hourly(3))

    assert actual["names"] == ["co2", "sst"]
    assert actual["values"][:, 1].tolist() == [290.0, 291.0, 292.0]
    assert actual["mask"].all()


def test_steps_missing_from_the_sst_series_are_masked(co2: pd.DataFrame) -> None:
    sst = sst_series(["2020-02-01 00:00", "2020-02-01 12:00"], [290.0, 292.0])

    actual = forcing.build_trajectory({"co2": co2, "sst": sst}, six_hourly(3))

    assert actual["mask"][:, 0].all()
    assert actual["mask"][:, 1].tolist() == [True, False, True]
    assert actual["values"][1, 1].item() == 0.0


def test_non_finite_values_are_masked(co2: pd.DataFrame) -> None:
    sst = sst_series(pd.date_range(START, periods=2, freq="6h"), [float("nan"), 290.0])

    actual = forcing.build_trajectory({"co2": co2, "sst": sst}, six_hourly(2))

    assert actual["mask"][:, 1].tolist() == [False, True]
    assert torch.isfinite(actual["values"]).all()


def test_the_first_of_duplicated_rows_is_used() -> None:
    sst = sst_series(["2020-02-01", "2020-02-01"], [290.0, 295.0])

    actual = forcing.build_trajectory({"sst": sst}, [START])

    assert actual["values"].tolist() == [[290.0]]


def test_a_trajectory_needs_at_least_one_forcing() -> None:
    with pytest.raises(ValueError, match="At least one forcing"):
        forcing.build_trajectory({}, six_hourly(1))


def test_trajectory_round_trips_with_weights_only_load(co2: pd.DataFrame, tmp_path) -> None:
    sst = sst_series(pd.date_range(START, periods=2, freq="6h"), [290.0, 291.0])
    trajectory = forcing.build_trajectory({"co2": co2, "sst": sst}, six_hourly(2))

    torch.save(trajectory, tmp_path / "t.pt")
    loaded = torch.load(tmp_path / "t.pt", weights_only=True)

    assert loaded["names"] == ["co2", "sst"]
    assert torch.equal(loaded["values"], trajectory["values"])
    assert torch.equal(loaded["mask"], trajectory["mask"])


def test_forcing_args_split_into_name_and_path(tmp_path) -> None:
    assert forcing.parse_forcing_arg(f"sst={tmp_path}/a=b.csv") == ("sst", tmp_path / "a=b.csv")


@pytest.mark.parametrize("value", ["co2", "co2=", "wind=x.csv"])
def test_malformed_forcing_args_are_rejected(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        forcing.parse_forcing_arg(value)


def test_forcing_series_are_read_by_name(tmp_path) -> None:
    path = tmp_path / "co2.csv"
    pd.DataFrame({"time": ["2020-01-01"], "co2_ppm": [410.0]}).to_csv(path, index=False)

    series = forcing.read_forcing_series([("co2", path)])

    assert list(series) == ["co2"]
    assert series["co2"]["time"].dtype.kind == "M"


def test_a_forcing_may_not_be_given_twice(tmp_path) -> None:
    with pytest.raises(ValueError, match="unique"):
        forcing.read_forcing_series([("co2", tmp_path / "a.csv"), ("co2", tmp_path / "b.csv")])


def make_trajectory(names, steps=3):
    values = torch.arange(steps * len(names), dtype=torch.float32).reshape(steps, len(names))
    mask = torch.ones(steps, len(names), dtype=torch.bool)
    mask[1, -1] = False
    return {"names": list(names), "values": values, "mask": mask}


def test_select_forcing_follows_the_models_order():
    values, mask = forcing.select_forcing(make_trajectory(["co2", "sst"]), ("sst", "co2"), 3)

    assert values.tolist() == [[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]]
    assert mask.tolist() == [[True, True], [False, True], [True, True]]


def test_select_forcing_ignores_columns_the_model_does_not_use():
    values, mask = forcing.select_forcing(make_trajectory(["co2", "sst"]), ("co2",), 3)

    assert values.shape == mask.shape == (3, 1)
    assert values[:, 0].tolist() == [0.0, 2.0, 4.0]


def test_select_forcing_rejects_a_missing_forcing():
    with pytest.raises(ValueError, match="missing: \\['sst'\\]"):
        forcing.select_forcing(make_trajectory(["co2"]), ("co2", "sst"), 3)


def test_select_forcing_rejects_a_trajectory_shorter_than_the_rollout():
    with pytest.raises(ValueError, match="needs at least one step"):
        forcing.select_forcing(make_trajectory(["co2"], steps=2), ("co2",), 3)
