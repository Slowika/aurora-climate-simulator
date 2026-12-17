"""Data preparation scripts and helpers for Aurora Climate Simulator.

Modules
-------
azure_ml
    Shared Azure ML plumbing used by some data-producer scripts.
era5_utils
    Helpers shared by the ERA5 fetch producers (source store, 6-hourly time axis).
fetch_co2_forcing
    CLI producer: fetch input4MIPs CO2 concentration data for a given SSP scenario.
fetch_era5
    CLI producer: fetch ERA5 data from the Google Cloud Platform analysis-ready dataset.
fetch_sst_forcing
    CLI producer: fetch the ERA5 global ocean-mean sea surface temperature as a forcing series.
"""
