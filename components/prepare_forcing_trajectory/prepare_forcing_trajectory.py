"""Pipeline component: build the forcing trajectory for a rollout.

Looks up, for each 6-hourly step of the rollout, the forcing terms the model can be
conditioned on:

- `co2`: the input4MIPs-derived monthly CO2 concentration (ppm), repeating the month's
  value across its steps, no interpolation.
- `sst`: the ERA5 global ocean-mean sea surface temperature (K) at exactly that step.
  Optional; a step it does not cover is masked out as missing rather than approximated.

The result is saved with `torch.save` as a dict:

- `names`: list of forcing names, one per column.
- `values`: float32 tensor `(num_steps, len(names))`; masked entries hold 0.
- `mask`: bool tensor `(num_steps, len(names))`; True where the value is present.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

SIX_HOURS = pd.Timedelta(hours=6)


def co2_ppm_for(co2: pd.DataFrame, when: pd.Timestamp) -> float:
    """Look up the monthly-mean CO2 ppm for `when`, falling back to the nearest month."""
    exact = co2[(co2["time"].dt.year == when.year) & (co2["time"].dt.month == when.month)]
    if len(exact):
        return float(exact["co2_ppm"].iloc[0])
    idx = (co2["time"] - when).abs().idxmin()
    return float(co2.loc[idx, "co2_ppm"])


def build_trajectory(
    co2: pd.DataFrame,
    sst: pd.DataFrame | None,
    start_time: pd.Timestamp,
    num_steps: int,
) -> dict:
    """Build the forcing trajectory for the `num_steps` steps after `start_time`.

    Parameters
    ----------
    co2 : pd.DataFrame
        Monthly CO2 series with columns "time" and "co2_ppm".
    sst : pd.DataFrame | None
        6-hourly SST series with columns "time" and "sst_k", or None to omit SST.
    start_time : pd.Timestamp
        Time of the last initial-condition step; the first forced step is 6 hours later.
    num_steps : int
        Number of 6-hourly rollout steps.

    Returns
    -------
    dict
        The `names`, `values` and `mask` described in the module docstring.

    """
    step_times = [start_time + (i + 1) * SIX_HOURS for i in range(num_steps)]

    names = ["co2"]
    columns = [[co2_ppm_for(co2, when) for when in step_times]]
    present = [[True] * num_steps]

    if sst is not None:
        sst_by_time = sst.drop_duplicates("time").set_index("time")["sst_k"]
        looked_up = [sst_by_time.get(when) for when in step_times]
        is_present = [v is not None and not pd.isna(v) for v in looked_up]
        names.append("sst")
        columns.append([float(v) if ok else 0.0 for v, ok in zip(looked_up, is_present)])
        present.append(is_present)

    return {
        "names": names,
        "values": torch.tensor(columns, dtype=torch.float32).T.contiguous(),
        "mask": torch.tensor(present, dtype=torch.bool).T.contiguous(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--co2-data", required=True)
    parser.add_argument("--sst-data", default=None, help="Optional ERA5 SST series CSV.")
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--num-steps", required=True, type=int)
    parser.add_argument("--forcing-trajectory", required=True)
    args = parser.parse_args()

    logger.info(
        f"Preparing {args.num_steps}-step forcing trajectory from {args.start_time} "
        f"using {args.co2_data}" + (f" and {args.sst_data}..." if args.sst_data else "...")
    )
    co2 = pd.read_csv(args.co2_data, parse_dates=["time"])
    sst = pd.read_csv(args.sst_data, parse_dates=["time"]) if args.sst_data else None
    trajectory = build_trajectory(co2, sst, pd.Timestamp(args.start_time), args.num_steps)

    out_path = Path(args.forcing_trajectory)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trajectory, out_path)
    missing = (~trajectory["mask"]).sum(dim=0).tolist()
    logger.info(
        f"Wrote {args.num_steps}-step forcing trajectory {trajectory['names']} -> {out_path}; "
        f"missing steps per forcing: {missing}"
    )


if __name__ == "__main__":
    main()
