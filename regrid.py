# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Modification Notice
# This file has been modified to be able to select a subset of the data.
# ==============================================================================
r"""Run WeatherBench 2 regridding pipeline.

Only rectilinear grids (one dimensional lat/lon coordinates) on the input Zarr
file are supported, but irregular spacing is OK.

Example Usage:
  ```
  export BUCKET=my-bucket
  export PROJECT=my-project
  export REGION=us-central1

  python scripts/regrid.py \
    --input_path=gs://weatherbench2/datasets/era5/1959-2022-6h-1440x721.zarr \
    --output_path=gs://$BUCKET/datasets/era5/$USER/1959-2022-6h-64x33.zarr \
    --output_chunks="time=100" \
    --longitude_nodes=64 \
    --latitude_nodes=33 \
    --latitude_spacing=equiangular_with_poles \
    --regridding_method=conservative \
    --runner=DataflowRunner \
    -- \
    --project=$PROJECT \
    --region=$REGION \
    --temp_location=gs://$BUCKET/tmp/ \
    --setup_file=./setup.py \
    --requirements_file=./scripts/dataflow-requirements.txt \
    --job_name=regrid-$USER
  ```
"""
import os

import apache_beam as beam
import numpy as np
import xarray_beam
from absl import app, flags
from weatherbench2 import flag_utils, regridding

INPUT_PATH = flags.DEFINE_string('input_path', None, help='zarr inputs')
OUTPUT_PATH = flags.DEFINE_string('output_path', None, help='zarr outputs')
OUTPUT_CHUNKS = flag_utils.DEFINE_chunks(
    'output_chunks', '', help='desired chunking of output zarr'
)
LATITUDE_NODES = flags.DEFINE_integer(
    'latitude_nodes', None, help='number of desired latitude nodes'
)
LONGITUDE_NODES = flags.DEFINE_integer(
    'longitude_nodes', None, help='number of desired longitude nodes'
)
LATITUDE_SPACING = flags.DEFINE_enum_class(
    'latitude_spacing',
    regridding.LatitudeSpacing.EQUIANGULAR_WITH_POLES,
    regridding.LatitudeSpacing,
    help='Desired latitude spacing.',
)
LONGITUDE_SCHEME = flags.DEFINE_enum_class(
    'longitude_scheme',
    regridding.LongitudeScheme.START_AT_ZERO,
    regridding.LongitudeScheme,
    help=(
        'What values the output longitude dimension will have. With Δ = 360 /'
        ' LONGITUDE_NODES, "START_AT_ZERO" means longitude=[0, ..., 360 - Δ].'
        ' "CENTER_AT_ZERO" means longitude=[-180 + Δ/2, ..., 180 - Δ/2]'
    ),
)
REGRIDDING_METHOD = flags.DEFINE_enum(
    'regridding_method',
    'conservative',
    ['nearest', 'bilinear', 'conservative'],
    help='regridding method',
)
LATITUDE_NAME = flags.DEFINE_string(
    'latitude_name', 'latitude', help='Name of latitude dimension in dataset'
)
LONGITUDE_NAME = flags.DEFINE_string(
    'longitude_name', 'longitude', help='Name of longitude dimension in dataset'
)
NUM_THREADS = flags.DEFINE_integer(
    'num_threads',
    None,
    help='Number of chunks to read/write in parallel per worker.',
)
RUNNER = flags.DEFINE_string('runner', None, 'beam.runners.Runner')


def main(argv):
  source_ds, input_chunks = xarray_beam.open_zarr(INPUT_PATH.value)

  # Select variables, levels, time range and time stride
  vars_env = os.environ.get('VARIABLES')
  if vars_env:
    requested_vars = [v.strip() for v in vars_env.split(',') if v.strip()]
    missing_vars = [v for v in requested_vars if v not in source_ds]
    if missing_vars:
      raise ValueError(f'Variables not found in dataset: {missing_vars}')
    source_ds = source_ds[requested_vars]

  levels_env = os.environ.get('LEVELS')
  requested_levels = None
  if levels_env and 'level' in source_ds.dims:
    level_dtype = source_ds.coords['level'].dtype
    requested_levels = [
        level_dtype.type(val.strip()) for val in levels_env.split(',') if val.strip()
    ]
    source_ds = source_ds.sel(level=requested_levels)

  source_ds = source_ds.sel(
      time=slice(os.environ.get('TIME_START'), os.environ.get('TIME_END'))
  )
  source_ds = source_ds.isel(
      time=slice(None, None, int(os.environ.get('TIME_STRIDE', 1)))
  )

  # Rename latitude/longitude names
  renames = {
      LONGITUDE_NAME.value: 'longitude',
      LATITUDE_NAME.value: 'latitude',
  }
  source_ds = source_ds.rename(renames)
  input_chunks = {renames.get(k, k): v for k, v in input_chunks.items()}
  input_chunks = {k: v for k, v in input_chunks.items() if k in source_ds.dims}

  # Lat/lon must be single chunk for regridding.
  input_chunks['longitude'] = -1
  input_chunks['latitude'] = -1

  old_lon = source_ds.coords['longitude'].data
  old_lat = source_ds.coords['latitude'].data

  new_lon = regridding.longitude_values(
      LONGITUDE_SCHEME.value,
      LONGITUDE_NODES.value,  # pyrefly: ignore[bad-argument-type]
  )
  new_lat = regridding.latitude_values(
      LATITUDE_SPACING.value,
      LATITUDE_NODES.value,  # pyrefly: ignore[bad-argument-type]
  )

  regridder_cls = {
      'nearest': regridding.NearestRegridder,
      'bilinear': regridding.BilinearRegridder,
      'conservative': regridding.ConservativeRegridder,
  }[REGRIDDING_METHOD.value]

  source_grid = regridding.Grid.from_degrees(lon=old_lon, lat=np.sort(old_lat))
  target_grid = regridding.Grid.from_degrees(lon=new_lon, lat=new_lat)
  regridder = regridder_cls(source_grid, target_grid)

  template = (
      xarray_beam.make_template(source_ds)
      .isel(longitude=0, latitude=0, drop=True)
      .expand_dims(longitude=new_lon, latitude=new_lat)
      .transpose(..., 'longitude', 'latitude')
  )
  itemsize = max(var.dtype.itemsize for var in template.values())

  output_chunks = input_chunks.copy()
  if requested_levels is not None:
    output_chunks['level'] = len(requested_levels)
  output_chunks.update(OUTPUT_CHUNKS.value)
  output_chunks['time'] = min(output_chunks['time'], source_ds.sizes['time'])
  print('OUTPUT_CHUNKS:', repr(output_chunks))

  with beam.Pipeline(runner=RUNNER.value, argv=argv) as root:
    _ = (
        root
        | xarray_beam.DatasetToChunks(
            source_ds,
            input_chunks,
            split_vars=True,
            num_threads=NUM_THREADS.value,
        )
        | 'Regrid'
        >> beam.MapTuple(lambda k, v: (k, regridder.regrid_dataset(v)))
        | xarray_beam.Rechunk(
            template.sizes,  # pyrefly: ignore[bad-argument-type]
            input_chunks,
            output_chunks,
            itemsize=itemsize,
        )
        | xarray_beam.ChunksToZarr(
            OUTPUT_PATH.value,
            template,
            output_chunks,
            num_threads=NUM_THREADS.value,
        )
    )


if __name__ == '__main__':
  app.run(main)