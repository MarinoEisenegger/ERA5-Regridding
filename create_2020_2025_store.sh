#!/bin/bash
#SBATCH --job-name=build_eval
#SBATCH --partition=preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=460000
#SBATCH --time=00:30:00
#SBATCH -A ab016
#SBATCH --output=logs/build_eval_%j.out

set -euo pipefail

WORKDIR=/capstor/store/cscs/swissai/ab016/meisenegger/era5_data_handling
OUTPUT=${WORKDIR}/regridded_data/era5_1.5deg_2020_2025.zarr

source "${WORKDIR}/.venv/bin/activate"
cd "${WORKDIR}"

python create_2020_2025_store.py ${OUTPUT}