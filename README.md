# ERA5 Regridding
Scripts for regridding 0.25deg (1440x721) ERA5 data down to 1.5deg (240x121).

## Requirements
- Python 3.13

## Installation
Install dependencies using your preferred package manager, e.g.:

```bash
pip install -r requirements.txt
```

or

```bash
uv pip install -r requirements.txt
```

## Scripts
### [regrid_2022_to_2025.sh](/regrid_2022_to_2025.sh)
Regrids the hourly 0.25deg data from two files covering the years 2022 to 2025-07-31 18:00 into a 6-hourly 1.5 data store.  
All original time-dependent fields can simply be sampled 6-hourly and regridded.  
To compute precipitation_6h we however have to sample 1-hourly, regrid and then compute the 6-hourly sum. For the first timestamp (2022-01-01 00:00) we lack the five previous hours, thus we simply copy that one value from an existing 1.5deg store which covers 2022.  
The static fields are also copied over from the existing 1.5deg store, as they are not all present in the 0.25deg stores.
The sea_surface_temperature field differs from the existing 1.5deg store because it only sets a subset of the NaN-coordinates to NaN. We fix this issue by applying NaN to all the same coordinates as in the existing 1.5deg store, since these NaN-coordinates are consistent across all timestamps and thus a simple mask.

### [create_2020_2025_store.sh](/create_2020_2025_store.sh)
Creates a complete 1.5deg store for the years 2020 to 2025 (mainly for later evaluation of ExtremeWeatherBench events from 2020-2024).  
It combines the years 2020 to 2022 from the existing 1.5deg store, and adds 2023 to 2025-07-31 18:00 from the above created data store.
