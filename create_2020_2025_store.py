#!/usr/bin/env python3
"""Build a 2020-2025 six-hourly ERA5 1.5° store from the old and the new store.

Splice rule
-----------
Use the old store (1979-2022) for as long as it has data, starting at START.
Take everything after its last timestamp from the new 2022-2025 store.
Static fields, attributes and coordinate labels always come from the old store,
so the two parts share one grid definition.

Usage
-----
    python build_2020_2025_store.py regridded_data/era5_1.5deg_2020_2025.zarr
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import zarr

log = logging.getLogger("build_2020_2025")

OLD_STORE = Path("/capstor/store/cscs/swissai/ab016/ERA5_coarse/era5_1.5deg.zarr")
NEW_STORE = Path("regridded_data/era5_1.5deg_2022_2025.zarr")

START = "2020-01-01T00:00"
SIX_HOURS = np.timedelta64(6, "h")

SHARD_STEPS = 100                    # time steps per shard
CHUNK_ONE_DIMS = ("time", "level")   # on-disk chunk size 1 along these dims (as in the old store)
PRECIP_VAR = "total_precipitation_6hr"
SEAM_CHECK_STRIDE = 50               # compare every n-th overlapping timestep (keeps the check cheap)


def snap_horizontal_coords(ds: xr.Dataset, ref: xr.Dataset) -> xr.Dataset:
    """Use the reference's lat/lon labels after checking that the grids agree.

    Labels from independent regridding runs differ by ~1e-14, and xarray matches
    by exact label, so without this step alignment would produce NaNs.
    """
    for name in ("latitude", "longitude"):
        if ds.sizes[name] != ref.sizes[name] or not np.allclose(
                ds[name].values, ref[name].values, atol=1e-4):
            raise ValueError(f"{name} grids differ by more than float noise")
    return ds.assign_coords(latitude=ref.latitude.drop_encoding(),
                            longitude=ref.longitude.drop_encoding())


def time_dependent_vars(ds: xr.Dataset) -> list[str]:
    return [v for v in ds.data_vars if "time" in ds[v].dims]


def build_dataset(old: xr.Dataset, new: xr.Dataset) -> xr.Dataset:
    """Splice old (up to its last timestamp) and new (after it) along time."""
    variables = time_dependent_vars(new)
    missing = [v for v in variables if v not in old.data_vars]
    if missing:
        raise ValueError(f"variables missing from the old store: {missing}")

    levels = new.level.values
    if not np.isin(levels, old.level.values).all():
        raise ValueError("new store has levels that the old store lacks")

    old_part = old[variables].sel(level=levels, time=slice(START, None)).drop_encoding()
    old_last = old_part.time.values[-1]
    new_part = new[variables].drop_encoding()
    new_part = new_part.sel(time=new_part.time > old_last)
    log.info("old part: %s -> %s (%d steps)", old_part.time.values[0], old_last, old_part.sizes["time"])
    if new_part.sizes["time"] == 0:
        log.warning("old store already covers the full new range; nothing taken from the new store")
    else:
        log.info("new part: %s -> %s (%d steps)", new_part.time.values[0],
                 new_part.time.values[-1], new_part.sizes["time"])
        new_part = snap_horizontal_coords(new_part, old)
        new_part = new_part.assign_coords(level=old_part.level)

    ds = xr.concat([old_part, new_part], dim="time", join="exact",
                   data_vars="minimal", coords="minimal", compat="override")
    if not (np.diff(ds.time.values) == SIX_HOURS).all():
        raise ValueError("time axis has gaps, duplicates or irregular spacing at the seam")

    # static fields and attributes from the old store
    for name, da in old.data_vars.items():
        if "time" not in da.dims:
            ds[name] = da.drop_encoding().compute()
            ds[name].attrs = dict(da.attrs)
    ds.attrs = dict(old.attrs)
    for name in variables:
        ds[name].attrs = dict(old[name].attrs)
    ds["vertical_velocity"].attrs.update(
        units="Pa s**-1", standard_name="lagrangian_tendency_of_air_pressure")
    return ds


def build_encoding(ds: xr.Dataset) -> dict[str, dict]:
    """chunk = 1 along time/level; shard = SHARD_STEPS along time; full extent elsewhere."""
    encoding = {}
    for name, da in ds.data_vars.items():
        if "time" not in da.dims:
            continue
        encoding[name] = {
            "chunks": tuple(1 if d in CHUNK_ONE_DIMS else n for d, n in zip(da.dims, da.shape)),
            "shards": tuple(SHARD_STEPS if d == "time" else n for d, n in zip(da.dims, da.shape)),
            "compressors": [zarr.codecs.ZstdCodec(level=5)],
        }
    return encoding


def write_store(ds: xr.Dataset, path: Path) -> None:
    # dask chunks == shard shape on every dim, so each task writes whole shards
    ds = ds.chunk({d: (SHARD_STEPS if d == "time" else -1) for d in ds.sizes})
    log.info("writing %s %s", path, dict(ds.sizes))
    ds.to_zarr(path, mode="w", zarr_format=3, encoding=build_encoding(ds))


def verify_store(path: Path, old: xr.Dataset, new: xr.Dataset) -> None:
    store = xr.open_zarr(path)

    n_nan = int(store[PRECIP_VAR].isnull().sum())
    if n_nan:
        raise RuntimeError(f"{PRECIP_VAR} contains {n_nan} NaNs")

    # Seam check: where old and new overlap, they should agree to regridding noise.
    overlap = np.intersect1d(old.time.values, new.time.values)[::SEAM_CHECK_STRIDE]
    if overlap.size:
        new_snapped = snap_horizontal_coords(new, old)
        for name in ("2m_temperature", "geopotential", PRECIP_VAR):
            a = old[name].sel(time=overlap)
            b = new_snapped[name].sel(time=overlap)
            if "level" in a.dims:
                b = b.assign_coords(level=a.level.sel(level=b.level))
            diff = float(abs(a - b.transpose(*a.dims)).max())
            log.info("old vs new on overlap, %s: max |diff| = %.3e", name, diff)

    group = zarr.open_group(path, mode="r")
    for name in ("temperature", PRECIP_VAR, "land_sea_mask"):
        arr = group[name]
        log.info("%s: shape=%s chunks=%s shards=%s", name, arr.shape, arr.chunks,
                 getattr(arr, "shards", None))
    log.info("time range: %s -> %s", store.time.values[0], store.time.values[-1])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--old", type=Path, default=OLD_STORE)
    parser.add_argument("--new", type=Path, default=NEW_STORE)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"{args.output} already exists, refusing to overwrite it")
    partial = args.output.with_name(args.output.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)

    old = xr.open_zarr(args.old)
    new = xr.open_zarr(args.new)

    ds = build_dataset(old, new)
    write_store(ds, partial)
    verify_store(partial, old, new)
    partial.rename(args.output)      # the final path only ever holds a verified store
    log.info("wrote %s", args.output)


if __name__ == "__main__":
    main()