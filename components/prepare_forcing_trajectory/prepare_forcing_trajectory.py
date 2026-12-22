"""Pipeline component: build the forcing trajectory for a rollout.

Looks up, for each 6-hourly step of the rollout, every forcing it is given a source series for
(see `aurora_cs.forcing` for the forcings, their lookup and the trajectory format):

- `co2`: the input4MIPs-derived monthly CO2 concentration (ppm), repeating the month's value
  across its steps, no interpolation.
- `log_co2`: log(CO2 ppm), from the same series as `co2`.
- `sst`: the ERA5 global ocean-mean sea surface temperature (K) at exactly that step.

Forcings are optional (a CO2-only model needs no SST), and a step a series does not cover is
masked out as missing rather than approximated. The result is saved with `torch.save`.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

from aurora_cs.forcing import build_trajectory, parse_forcing_arg, read_forcing_series

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

SIX_HOURS = pd.Timedelta(hours=6)


def step_times(start_time: pd.Timestamp, num_steps: int) -> list[pd.Timestamp]:
    """The `num_steps` 6-hourly times after `start_time`, the time of the last initial-condition step."""
    return [start_time + (i + 1) * SIX_HOURS for i in range(num_steps)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forcing",
        action="append",
        type=parse_forcing_arg,
        required=True,
        metavar="NAME=PATH",
        help="A forcing and the CSV of its source series; repeat for each forcing.",
    )
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--num-steps", required=True, type=int)
    parser.add_argument("--forcing-trajectory", required=True)
    args = parser.parse_args()

    logger.info(
        f"Preparing {args.num_steps}-step forcing trajectory from {args.start_time} "
        f"using {', '.join(f'{name}={path}' for name, path in args.forcing)}..."
    )
    series = read_forcing_series(args.forcing)
    times = step_times(pd.Timestamp(args.start_time), args.num_steps)
    trajectory = build_trajectory(series, times)

    out_path = Path(args.forcing_trajectory)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trajectory, out_path)
    missing = dict(zip(trajectory["names"], (~trajectory["mask"]).sum(dim=0).tolist()))
    logger.info(
        f"Wrote {args.num_steps}-step forcing trajectory {trajectory['names']} -> {out_path}; "
        f"missing steps per forcing: {missing}"
    )


if __name__ == "__main__":
    main()
