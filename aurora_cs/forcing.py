"""The forcing terms AuroraCS can be conditioned on, and how they are looked up.

One registry (`FORCINGS`) names every forcing and how it is read from its source series, scaled
for the model and logged. Training, the forcing trajectory preparation and the rollout all go
through it, so adding a forcing means adding an entry here rather than touching each consumer.

A forcing trajectory is a dict, saved with `torch.save`, of:

- `names`: list of forcing names, one per column.
- `values`: float32 tensor `(num_steps, len(names))`; masked entries hold 0.
- `mask`: bool tensor `(num_steps, len(names))`; True where the value is present.

Missing data is never approximated: a time the source series does not cover, or covers with a
non-finite value, is masked out.
"""

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class Forcing:
    """One forcing term and how it is read from its source series.

    Attributes
    ----------
    name : str
        Name the model knows the forcing by.
    column : str
        Value column in the source CSV (which also has a "time" column).
    cadence : "monthly" | "exact"
        "monthly" repeats a month's value across all of its steps; "exact" needs a value at
        exactly the step's timestamp.
    mean, scale : float
        Standardisation applied by the model: `(value - mean) / scale`. Raw values make the
        first optimiser step blow the loss up, so these put each forcing near unit scale.
    metric : str
        MLflow metric name the rollout logs the forcing under.
    transform : Callable[[np.ndarray], np.ndarray]
        Applied to the raw column values before standardisation. Identity by default; a value
        that becomes non-finite under `transform` is masked out like missing data.
    source : str | None
        Another registered forcing whose series this one reads too, e.g. `log_co2`'s is `co2`.
        Requesting `source` then includes this forcing automatically. `None` by default.

    """

    name: str
    column: str
    cadence: Literal["monthly", "exact"]
    mean: float
    scale: float
    metric: str
    transform: Callable[[np.ndarray], np.ndarray] = lambda values: values  # noqa: E731
    source: str | None = None


FORCINGS: dict[str, Forcing] = {
    forcing.name: forcing
    for forcing in (
        # Input4MIPs-derived monthly CO2 in ppm: ~350-430 for the historical period.
        Forcing("co2", "co2_ppm", "monthly", mean=350.0, scale=100.0, metric="forcing_co2_ppm"),
        # log(CO2 ppm), derived from `co2`'s own series: CO2 forcing is roughly logarithmic.
        Forcing(
            "log_co2", "co2_ppm", "monthly", mean=math.log(350.0), scale=0.25,
            metric="forcing_log_co2_ppm", transform=np.log, source="co2",
        ),
        # ERA5 global ocean-mean SST in K at 6-hourly steps: ~288-292.
        Forcing("sst", "sst_k", "exact", mean=290.0, scale=2.0, metric="forcing_sst_k"),
    )
}


def get_forcing(name: str) -> Forcing:
    """The registered forcing called `name`.

    Raises
    ------
    ValueError
        If no such forcing is registered.

    """
    try:
        return FORCINGS[name]
    except KeyError:
        raise ValueError(f"Unknown forcing '{name}'; known forcings: {sorted(FORCINGS)}.") from None


def model_config(names: Sequence[str]) -> dict:
    """The `AuroraCS` forcing arguments (names and standardisation) for `names`, in that order."""
    forcings = [get_forcing(name) for name in names]
    return {
        "forcing_names": tuple(names),
        "forcing_mean": tuple(f.mean for f in forcings),
        "forcing_scale": tuple(f.scale for f in forcings),
    }


def metric_name(name: str) -> str:
    """MLflow metric name for the forcing `name`; forcings the registry lacks are `forcing_<name>`."""
    return FORCINGS[name].metric if name in FORCINGS else f"forcing_{name}"


def parse_forcing_arg(value: str) -> tuple[str, Path]:
    """Parse a `NAME=PATH` command-line value: a forcing and the CSV holding its series.

    Raises
    ------
    argparse.ArgumentTypeError
        If `value` is not `NAME=PATH` or NAME is not a registered forcing.

    """
    name, separator, path = value.partition("=")
    if not separator or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got '{value}'")
    try:
        get_forcing(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return name, Path(path)


def read_forcing_series(specs: Sequence[tuple[str, Path]]) -> dict[str, pd.DataFrame]:
    """Read the source series of each `(name, path)` of `parse_forcing_arg`, keyed by name, plus
    any forcing derived from one of them (`Forcing.source`) not already given explicitly.

    Raises
    ------
    ValueError
        If `specs` is empty or names a forcing twice.

    """
    names = [name for name, _ in specs]
    if not names:
        raise ValueError("At least one forcing is required.")
    if len(set(names)) != len(names):
        raise ValueError(f"Forcings must be unique, got {names}.")
    series = {name: pd.read_csv(path, parse_dates=["time"]) for name, path in specs}
    for derived in FORCINGS.values():
        if derived.source in series and derived.name not in series:
            series[derived.name] = series[derived.source]
    return series


def lookup(
    series: pd.DataFrame, forcing: Forcing, times: Sequence[pd.Timestamp]
) -> tuple[np.ndarray, np.ndarray]:
    """Look up `forcing` at each of `times`.

    Parameters
    ----------
    series : pd.DataFrame
        Source series with a "time" column and the forcing's value column. If several rows
        share a month (monthly) or timestamp (exact), the first is used.
    forcing : Forcing
        The forcing being looked up.
    times : Sequence[pd.Timestamp]
        Timestamps to look the forcing up at.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Float64 values, 0 where the forcing is absent, and a bool array of where it is present.

    """
    index = pd.DatetimeIndex(times)
    if forcing.cadence == "monthly":
        by_month = series.assign(period=series["time"].dt.to_period("M")).drop_duplicates("period")
        found = by_month.set_index("period")[forcing.column].reindex(index.to_period("M"))
    else:
        found = series.drop_duplicates("time").set_index("time")[forcing.column].reindex(index)
    raw = found.to_numpy(dtype=float)
    # Suppress warnings from e.g. `log` of a non-finite/non-positive value; masked out below.
    with np.errstate(invalid="ignore", divide="ignore"):
        values = forcing.transform(raw)
    present = np.isfinite(values)
    return np.where(present, values, 0.0), present


def build_trajectory(series: Mapping[str, pd.DataFrame], times: Sequence[pd.Timestamp]) -> dict:
    """Build a forcing trajectory over `times`, with one column per forcing in `series`.

    Parameters
    ----------
    series : Mapping[str, pd.DataFrame]
        Source series keyed by forcing name; column order follows the mapping's order.
    times : Sequence[pd.Timestamp]
        The timestamps (rows) of the trajectory.

    Returns
    -------
    dict
        The `names`, `values` and `mask` described in the module docstring.

    """
    if not series:
        raise ValueError("At least one forcing is required.")
    looked_up = [lookup(data, get_forcing(name), times) for name, data in series.items()]
    return {
        "names": list(series),
        "values": torch.from_numpy(np.stack([v for v, _ in looked_up], axis=1)).float(),
        "mask": torch.from_numpy(np.stack([p for _, p in looked_up], axis=1)),
    }


def select_forcing(
    trajectory: dict, names: Sequence[str], num_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the model's forcing columns out of a trajectory, in the model's order.

    The trajectory may hold more forcings than the model uses (e.g., SST for a CO2-only
    model); the extra columns are ignored.

    Raises
    ------
    ValueError
        If the model needs a forcing the trajectory lacks, or the trajectory is shorter
        than `num_steps`.

    """
    available = list(trajectory["names"])
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(
            f"Forcing trajectory has {available} but the model needs {list(names)}; "
            f"missing: {missing}."
        )
    columns = [available.index(name) for name in names]
    values, mask = trajectory["values"][:, columns], trajectory["mask"][:, columns]
    if values.shape[0] < num_steps:
        raise ValueError(
            f"Forcing trajectory has {values.shape[0]} step(s) but num_steps is {num_steps}; "
            "it needs at least one step per rollout step."
        )
    return values, mask
