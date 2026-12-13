"""Helpers shared by the ERA5 fetch scripts (`fetch_era5`, `fetch_sst_forcing`).

The fetch jobs run with `data/` as their code root, so this module is imported by its bare name.
"""

import calendar
import logging

import gcsfs
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)

ZARR_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def open_era5(chunks: dict[str, int] | None) -> xr.Dataset:
    """Open the GCP ERA5 analysis-ready dataset anonymously.

    Parameters
    ----------
    chunks : dict[str, int] | None
        Dask chunking to open the store with, or None for lazy, non-dask arrays. Chunking the
        whole archive up front is slow, so callers that subset first should pass None.

    Returns
    -------
    xr.Dataset
        The source dataset.

    """
    logger.info("Opening source store: url=%s", ZARR_URL)
    gcs = gcsfs.GCSFileSystem(token="anon")  # noqa: S106
    return xr.open_zarr(gcs.get_mapper(ZARR_URL), chunks=chunks)


def six_hourly_times(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """List the 6-hourly timestamps of every calendar month touched by a date range.

    Parameters
    ----------
    start : pd.Timestamp
        Inclusive start of the date range; its whole month is included.
    end : pd.Timestamp
        Inclusive end of the date range; its whole month is included.

    Returns
    -------
    pd.DatetimeIndex
        Timestamps at 00, 06, 12 and 18 UTC from the first day of `start`'s month to the
        last day of `end`'s month.

    """
    _, last_day = calendar.monthrange(end.year, end.month)
    return pd.date_range(
        pd.Timestamp(year=start.year, month=start.month, day=1),
        pd.Timestamp(year=end.year, month=end.month, day=last_day, hour=23),
        freq="6h",
    )
