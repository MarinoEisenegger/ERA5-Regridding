#!/bin/bash
#SBATCH --job-name=build_era5
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --time=02:00:00
#SBATCH -A ab016
#SBATCH --output=logs/build_era5_%j.out

set -euo pipefail

WORKDIR=/capstor/store/cscs/swissai/ab016/meisenegger/era5_data_handling
TEMP_SCRATCH_DIR=/iopsstor/scratch/cscs/meisenegger/temp_regrid
OUTPUT=${WORKDIR}/regridded_data/era5_1.5deg_2022_2025.zarr

source "${WORKDIR}/.venv/bin/activate"
cd "${WORKDIR}"

python regrid_2022_to_2025.py ${OUTPUT} --workers 8 --scratch-dir ${TEMP_SCRATCH_DIR}