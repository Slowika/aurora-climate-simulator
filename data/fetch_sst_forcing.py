"""CLI producer: fetch ERA5 sea surface temperature (SST) as a scalar forcing series.

Reads `sea_surface_temperature` from the Google Cloud Platform ERA5 analysis-ready
dataset and reduces each 6-hourly step to the global ocean mean, weighted by cos(latitude).
Writes a CSV with columns "time" and "sst_k" (kelvin) to an output file.

    python fetch_sst_forcing.py --start-date 2020-01-01 --end-date 2020-03-01 \
        --output ~/data/sst/sst.csv

ERA5 only covers the past, so this series cannot condition rollouts into the future.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from era5_utils import open_era5, six_hourly_times

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

SST_VARIABLE = "sea_surface_temperature"


def ocean_mean_sst(ds: xr.Dataset, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Reduce SST fields to a cos(latitude)-weighted ocean-mean series.

    ERA5 SST is NaN over land, which is excluded from the mean. Steps with no finite ocean
    cell (e.g., missing source data) are dropped, so downstream consumers see them as
    missing rather than as a bogus value.

    Parameters
    ----------
    ds : xr.Dataset
        Source ERA5 dataset containing `sea_surface_temperature`.
    times : pd.DatetimeIndex
        Timestamps to select.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns "time" and "sst_k".

    """
    # Selecting by explicit timestamps (not a slice) raises if the source lacks any of them.
    # Select before chunking: the source has ~1.3M hourly steps, and chunking it first builds a
    # dask graph that takes minutes and several GB just to construct.
    sst = ds[SST_VARIABLE].sel(time=times).chunk({"time": 1})
    weights = np.cos(np.deg2rad(sst["latitude"]))
    mean = sst.weighted(weights).mean(("latitude", "longitude")).compute()

    df = pd.DataFrame({"time": mean["time"].to_numpy(), "sst_k": mean.to_numpy()})
    finite = np.isfinite(df["sst_k"])
    if not finite.all():
        logger.warning("Dropping %d step(s) without finite SST", int((~finite).sum()))
    return df[finite].reset_index(drop=True)


def main() -> None:
    """Fetch ERA5 SST forcing data for a given date range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start-date",
        type=pd.Timestamp,
        required=True,
        help=(
            "Inclusive start date for fetching SST data in YYYY-MM-DD format. "
            "Dates part way through a month will fetch the entire month's data."
        ),
    )
    parser.add_argument(
        "--end-date",
        type=pd.Timestamp,
        required=True,
        help=(
            "Inclusive end date for fetching SST data in YYYY-MM-DD format. "
            "Dates part way through a month will fetch the entire month's data."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="File to which fetched SST forcing CSV data will be written.",
    )
    args = parser.parse_args()

    ds = open_era5(chunks=None)

    times = six_hourly_times(args.start_date, args.end_date)
    logger.info("Computing ocean-mean SST: steps=%d", len(times))
    sst = ocean_mean_sst(ds, times)

    logger.info("Writing %d row(s): path=%s", len(sst), args.output)
    sst.to_csv(args.output, index=False)

    logger.info("Done.")


if __name__ == "__main__":
    main()
