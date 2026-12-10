#!/usr/bin/env python3
"""Build the final 6-hourly ERA5 1.5° store for 2022-2025.

Pipeline
--------
1. Regrid (via ``regrid.py``, run as subprocesses, in parallel):
     - 11 state variables, every 6th hour, in half-year periods
     - hourly total precipitation, in two-year periods (one per input store)
2. Assemble one dataset:
     - concatenate the six-hourly parts along time
     - copy coordinates/attributes and the static fields from the old store
     - accumulate hourly precipitation to ``total_precipitation_6hr``
3. Write one Zarr 3 store (sharded), verify it, and remove the intermediates.

Precipitation convention
------------------------
ERA5 ``tp`` at time t is the accumulation over the hour *ending* at t, so the
6-hour total at t is the sum of the hourly values at t-5h ... t. The only
six-hourly stamp this cannot be computed for is 2022-01-01 00:00 (it needs
2021-12-31 19:00-23:00); that single field is taken from the old store.

Usage
-----
    python build_era5_dataset.py regridded_data/era5_1.5deg_2022_2025.zarr
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
import zarr

log = logging.getLogger("build_era5")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
WORKDIR = Path("/capstor/store/cscs/swissai/ab016/meisenegger/ERA5-Regridding")
REGRID_SCRIPT = WORKDIR / "regrid.py"
LOG_DIR = WORKDIR / "logs"

SST_VAR = "sea_surface_temperature"
MASK_CHECK_STRIDE = 1          # sanity-check that the old store's SST NaN mask is static

# Old 6-hourly store (1979-2022): source of static fields, attributes, the
# coordinate labels, and the one precipitation field we cannot compute.
OLD_STORE = Path("/capstor/store/cscs/swissai/ab016/ERA5_coarse/era5_1.5deg.zarr")

WEATHERBENCH_DIR = Path("/capstor/store/cscs/swissai/weatherbench")
INPUT_BY_YEAR = {
    2022: WEATHERBENCH_DIR / "weatherbench2_2022_2023.zarr",
    2023: WEATHERBENCH_DIR / "weatherbench2_2022_2023.zarr",
    2024: WEATHERBENCH_DIR / "weatherbench2_2024_2025.zarr",
    2025: WEATHERBENCH_DIR / "weatherbench2_2024_2025.zarr",
}

STATE_VARIABLES = (
    "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
    "mean_sea_level_pressure", "sea_surface_temperature", "geopotential",
    "temperature", "u_component_of_wind", "v_component_of_wind",
    "specific_humidity", "vertical_velocity",
)
PRESSURE_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)

HOURLY_PRECIP_VAR = "total_precipitation"        # name in the hourly regridded stores
PRECIP_6H_VAR = "total_precipitation_6hr"        # name in the old and the final store

REGRID_ARGS = ("--longitude_nodes=240", "--latitude_nodes=121",
             "--latitude_spacing=equiangular_with_poles",
             "--regridding_method=conservative", "--runner=FnApiRunner",
             "--output_chunks=time=100")

EXPECTED_FIRST_TIME = np.datetime64("2022-01-01T00:00")
SHARD_STEPS = 100               # time steps per shard (one file per shard and variable)
MAX_ABS_DIFF_VS_OLD_M = 1e-5    # tolerance for the 2022 precipitation cross-check (metres)

CHUNK_ONE_DIMS = ("time", "level")  # on-disk chunk size 1 along these dims (as in the old store)


# --------------------------------------------------------------------------- #
# Step 1: regridding (subprocess calls to regrid.py)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegridJob:
    """One invocation of regrid.py."""
    name: str
    input_path: Path
    output_path: Path
    time_start: str
    time_end: str
    time_stride: int
    variables: tuple[str, ...]
    levels: tuple[int, ...] | None
    num_threads: int    # regrid.py --num_threads (parallel chunk I/O)
    omp_threads: int    # OMP_NUM_THREADS for the subprocess
    method: str = "conservative"   # NEW    


def build_state_jobs(scratch: Path) -> list[RegridJob]:
    """Six-hourly state variables, one job per half-year, in chronological order."""
    jobs = []
    for year, input_path in INPUT_BY_YEAR.items():
        for start, end in ((f"{year}-01-01", f"{year}-06-30"),
                           (f"{year}-07-01", f"{year}-12-31")):
            jobs.append(RegridJob(
                name=f"state_{start}_{end}", input_path=input_path,
                output_path=scratch / f"state_{start}_{end}.zarr",
                time_start=start, time_end=end, time_stride=6,
                variables=STATE_VARIABLES, levels=PRESSURE_LEVELS,
                num_threads=4, omp_threads=1))
    return jobs


def build_precip_jobs(scratch: Path) -> list[RegridJob]:
    """Hourly precipitation (stride 1, no levels), one job per input store."""
    years_by_input: dict[Path, list[int]] = {}
    for year, input_path in INPUT_BY_YEAR.items():
        years_by_input.setdefault(input_path, []).append(year)

    jobs = []
    for input_path, years in years_by_input.items():
        first, last = min(years), max(years)
        jobs.append(RegridJob(
            name=f"precip_{first}_{last}", input_path=input_path,
            output_path=scratch / f"precip_{first}_{last}.zarr",
            time_start=f"{first}-01-01", time_end=f"{last}-12-31", time_stride=1,
            variables=(HOURLY_PRECIP_VAR,), levels=None,
            num_threads=16, omp_threads=8))
    return jobs


def run_regrid_job(job: RegridJob) -> None:
    """Run regrid.py for one job. The output only appears under its final name on success."""
    if job.output_path.exists():
        log.info("[%s] already done, skipping", job.name)
        return

    tmp_path = job.output_path.with_name(job.output_path.name + ".tmp")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)  # leftover of an interrupted run

    # regrid.py is configured through environment variables; start from a clean slate
    # so that nothing from the calling shell (e.g. LEVELS) leaks into the job.
    env = {k: v for k, v in os.environ.items()
           if k not in {"LEVELS", "VARIABLES", "TIME_START", "TIME_END", "TIME_STRIDE"}}
    env.update(
        TIME_START=job.time_start, TIME_END=job.time_end,
        TIME_STRIDE=str(job.time_stride), VARIABLES=",".join(job.variables),
        JAX_PLATFORMS="cpu", OMP_NUM_THREADS=str(job.omp_threads), OPENBLAS_NUM_THREADS="1")
    if job.levels is not None:
        env["LEVELS"] = ",".join(str(level) for level in job.levels)

    regrid_args = [a for a in REGRID_ARGS if not a.startswith("--regridding_method")]
    regrid_args.append(f"--regridding_method={job.method}")
    cmd = [sys.executable, str(REGRID_SCRIPT),
           f"--input_path={job.input_path}", f"--output_path={tmp_path}",
           f"--num_threads={job.num_threads}", *regrid_args]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{job.name}.log"
    log.info("[%s] regridding %s -> %s (log: %s)", job.name, job.time_start, job.time_end, log_file)
    with open(log_file, "w") as fh:
        subprocess.run(cmd, env=env, cwd=WORKDIR, stdout=fh, stderr=subprocess.STDOUT, check=True)
    tmp_path.rename(job.output_path)


def run_regrid_jobs(jobs: list[RegridJob], workers: int) -> None:
    """Run all jobs in parallel; raise if any failed (finished jobs are kept for a rerun)."""
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_regrid_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                future.result()
                log.info("[%s] finished", job.name)
            except subprocess.CalledProcessError:
                log.error("[%s] FAILED, see %s", job.name, LOG_DIR / f"{job.name}.log")
                failed.append(job.name)
    if failed:
        raise SystemExit(f"Regridding failed for: {failed}. Rerun to retry only these.")


# --------------------------------------------------------------------------- #
# Step 2: assembling the dataset
# --------------------------------------------------------------------------- #
def open_concatenated(jobs: list[RegridJob]) -> xr.Dataset:
    """Open the regridded parts of the given jobs and concatenate them along time."""
    parts = [xr.open_zarr(job.output_path).drop_encoding() for job in jobs]
    return xr.concat(parts, dim="time", join="exact", data_vars="minimal",
                     coords="minimal", compat="override")


def check_regular_time(time: xr.DataArray, step: np.timedelta64, label: str) -> None:
    if not (np.diff(time.values) == step).all():
        raise ValueError(f"{label}: time axis has gaps, duplicates or irregular spacing")


def snap_horizontal_coords(obj, ref: xr.Dataset):
    """Replace latitude/longitude labels by the reference's.

    Independently regridded data differs from the reference by ~1e-14 in the
    coordinate labels. xarray matches by exact label, so without this step
    alignments silently produce NaNs. We first check the grids really agree.
    """
    for name in ("latitude", "longitude"):
        same_size = obj.sizes[name] == ref.sizes[name]
        if not (same_size and np.allclose(obj[name].values, ref[name].values, atol=1e-4)):
            raise ValueError(f"{name} grid differs from the reference store (not just float noise)")
    return obj.assign_coords(latitude=ref.latitude.drop_encoding(),
                             longitude=ref.longitude.drop_encoding())


def accumulate_precip_6h(precip_jobs: list[RegridJob], times_6h: xr.DataArray,
                         ref: xr.Dataset) -> xr.DataArray:
    """6-hour precipitation at ``times_6h``: sum of the hourly values at t-5h ... t."""
    hourly = open_concatenated(precip_jobs)[HOURLY_PRECIP_VAR]
    check_regular_time(hourly.time, np.timedelta64(1, "h"), "hourly precipitation")
    hourly = snap_horizontal_coords(hourly, ref).chunk(
        {"time": 720, "longitude": -1, "latitude": -1})

    # min_periods=6 -> NaN where the window is incomplete (only the first 5 hours)
    acc6 = hourly.rolling(time=6, min_periods=6).sum().sel(time=times_6h)

    # The single value we cannot compute: take it from the old store.
    first = times_6h.values[0]
    old_first = (ref[PRECIP_6H_VAR].sel(time=first).drop_vars("time")
                 .drop_encoding().compute().transpose(*acc6.isel(time=0).dims))
    old_first = snap_horizontal_coords(old_first, ref)
    acc6 = acc6.where(acc6.time != first, old_first)

    return acc6.transpose(*hourly.dims).astype("float32")


def sst_valid_mask(ref: xr.Dataset) -> xr.DataArray:
    """Boolean (lat, lon) mask, True where the old store has valid SST.

    The old store's mask is static over 1979-2022 (it was checked on a sample of
    timesteps). We take it from the first step and verify it on a strided sample,
    so a change in the mask is noticed instead of silently ignored.
    """
    sst = ref["sea_surface_temperature"]
    idx = np.unique(np.linspace(0, sst.sizes["time"] - 1, 50).astype(int))
    isn = sst.isel(time=idx).isnull()
    first = isn.isel(time=0)
    n_diff = int((isn != first).any(("latitude", "longitude")).sum())
    if n_diff:
        raise ValueError(f"SST NaN mask of the reference store is not static "
                         f"({n_diff} sampled timesteps differ from the first one)")
    return (~first).load()          # True = valid ocean point


def apply_sst_mask(ds: xr.Dataset, ref: xr.Dataset) -> xr.Dataset:
    """Set SST to NaN wherever the reference store's SST is NaN.

    The regridder skips NaNs, so coastal cells get a value from their valid ocean
    sub-cells. The old store propagates NaNs instead, so we copy its mask to stay
    consistent. Requires ds to already use the reference's lat/lon labels
    (see snap_horizontal_coords), otherwise where() would align on slightly
    different labels and silently produce all-NaN.
    """
    mask = sst_valid_mask(ref)

    # cells that the regridder left NaN but the reference considers valid -> must not happen
    first = ds[SST_VAR].isel(time=0).load()
    n_missing = int((first.isnull() & mask).sum())
    if n_missing:
        raise ValueError(f"{n_missing} cells are valid in the reference SST but NaN after regridding")
    log.info("SST mask: masking %d extra coastal/lake cells", int((first.notnull() & ~mask).sum()))

    attrs = dict(ds[SST_VAR].attrs)
    ds[SST_VAR] = ds[SST_VAR].where(mask)    # keeps dim order and dtype of ds[SST_VAR]
    ds[SST_VAR].attrs = attrs
    return ds


def assemble_dataset(state_jobs: list[RegridJob], precip_jobs: list[RegridJob],
                     ref: xr.Dataset) -> xr.Dataset:
    # 1. state variables
    ds = open_concatenated(state_jobs)
    check_regular_time(ds.time, np.timedelta64(6, "h"), "state variables")
    if ds.time.values[0] != EXPECTED_FIRST_TIME:
        raise ValueError(f"expected first time {EXPECTED_FIRST_TIME}, got {ds.time.values[0]}")
    if not set(ds.level.values) <= set(ref.level.values):
        raise ValueError("regridded levels are not contained in the reference store")

    # 2. coordinates and metadata from the old store
    ds = snap_horizontal_coords(ds, ref)
    ds.attrs = dict(ref.attrs)
    for name in ds.data_vars:
        if name in ref.data_vars:
            ds[name].attrs = dict(ref[name].attrs)
    ds["vertical_velocity"].attrs.update(
        units="Pa s**-1", standard_name="lagrangian_tendency_of_air_pressure")

    # 3. static (time-independent) fields from the old store
    for name, da in ref.data_vars.items():
        if "time" not in da.dims:
            ds[name] = da.drop_encoding().compute()
            ds[name].attrs = dict(da.attrs)
 
    # 3b. SST: apply the NaN mask of the old store
    ds = apply_sst_mask(ds, ref)

    # 4. 6-hourly precipitation
    ds[PRECIP_6H_VAR] = accumulate_precip_6h(precip_jobs, ds.time, ref)
    ds[PRECIP_6H_VAR].attrs = dict(ref[PRECIP_6H_VAR].attrs)
    return ds


# --------------------------------------------------------------------------- #
# Step 3: writing and verifying
# --------------------------------------------------------------------------- #
def build_encoding(ds: xr.Dataset) -> dict[str, dict]:
    """Chunk/shard layout of the time-dependent variables, matching the old store.

    chunk: 1 along time and level, full extent elsewhere
    shard: SHARD_STEPS along time, full extent elsewhere
    """
    encoding = {}
    for name, da in ds.data_vars.items():
        if "time" not in da.dims:
            continue  # static fields: small, single chunk
        encoding[name] = {
            "chunks": tuple(1 if d in CHUNK_ONE_DIMS else n for d, n in zip(da.dims, da.shape)),
            "shards": tuple(SHARD_STEPS if d == "time" else n for d, n in zip(da.dims, da.shape)),
            "compressors": [zarr.codecs.ZstdCodec(level=5)],
        }
    return encoding


def write_store(ds: xr.Dataset, path: Path) -> None:
    # Dask chunks == shard shape on every dim, so each dask task writes whole shards.
    ds = ds.chunk({d: (SHARD_STEPS if d == "time" else -1) for d in ds.sizes})
    log.info("writing %s %s", path, dict(ds.sizes))
    ds.to_zarr(path, mode="w", zarr_format=3, encoding=build_encoding(ds))


def verify_store(path: Path, ref: xr.Dataset) -> None:
    """Read the written store back and run the sanity checks. Raises on failure."""
    store = xr.open_zarr(path)
    precip = store[PRECIP_6H_VAR]

    n_nan = int(precip.isnull().sum())
    if n_nan:
        raise RuntimeError(f"{PRECIP_6H_VAR} contains {n_nan} NaNs")
    log.info("precip min/max: %.3e / %.3e m", float(precip.min()), float(precip.max()))

    # Same method as the old store? Compare over 2022 (old store covers 1979-2022).
    old = ref[PRECIP_6H_VAR].sel(time=slice("2022-01-01T06:00", "2022-12-31T18:00"))
    diff = float(abs(precip.sel(time=old.time) - old.transpose(*precip.dims)).max())
    log.info("max |new - old| for 2022 precipitation: %.3e m", diff)
    if diff > MAX_ABS_DIFF_VS_OLD_M:
        raise RuntimeError(f"precipitation differs from the old store by {diff:.3e} m "
                           "(check window convention, units, regridding method)")

    group = zarr.open_group(path, mode="r")
    for name in ("temperature", PRECIP_6H_VAR, "land_sea_mask"):
        arr = group[name]
        log.info("%s: shape=%s chunks=%s shards=%s", name, arr.shape, arr.chunks,
                 getattr(arr, "shards", None))

    # SST NaN pattern must equal the reference mask at every timestep
    mask = sst_valid_mask(ref)
    n_bad = int((store[SST_VAR].notnull() != mask).sum())
    if n_bad:
        raise RuntimeError(f"{SST_VAR}: {n_bad} (time, lat, lon) points differ from the reference mask")
    log.info("%s NaN mask matches the reference at all timesteps", SST_VAR)        


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="path of the final Zarr store")
    parser.add_argument("--reference", type=Path, default=OLD_STORE,
                        help="old 6-hourly store (statics, attributes, first precip field)")
    parser.add_argument("--scratch-dir", type=Path, default=None,
                        help="where intermediate regridded stores go (default: next to output)")
    parser.add_argument("--workers", type=int, default=8, help="parallel regrid.py processes")
    parser.add_argument("--keep-intermediates", action="store_true",
                        help="do not delete the regridded intermediate stores at the end")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    final_path = args.output
    partial_path = final_path.with_name(final_path.name + ".partial")
    scratch = args.scratch_dir or final_path.with_name(final_path.stem + "_intermediate")
    if final_path.exists():
        raise SystemExit(f"{final_path} already exists, refusing to overwrite it")
    scratch.mkdir(parents=True, exist_ok=True)
    if partial_path.exists():
        shutil.rmtree(partial_path)

    state_jobs = build_state_jobs(scratch)
    precip_jobs = build_precip_jobs(scratch)

    # Precipitation first: those jobs are the heaviest, so start them early.
    run_regrid_jobs(precip_jobs + state_jobs, workers=args.workers)

    ref = xr.open_zarr(args.reference)
    ds = assemble_dataset(state_jobs, precip_jobs, ref)

    write_store(ds, partial_path)
    verify_store(partial_path, ref)
    partial_path.rename(final_path)      # the final path only ever holds a verified store
    log.info("wrote %s", final_path)

    if not args.keep_intermediates:
        shutil.rmtree(scratch)
        log.info("removed intermediates in %s", scratch)


if __name__ == "__main__":
    main()