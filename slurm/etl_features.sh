#!/bin/bash
# ETL (2023-2025, Yellow + Uber + Lyft) -> zone reference data (CRZ, adjacency, GeoJSON) -> features
set -euo pipefail
cd /path/to/workdir/taxi
source slurm/env.sh
echo "host $(hostname) cores ${SLURM_CPUS_PER_TASK:-?} $(date)"
python src/etl.py
python src/zones.py
python src/features.py
echo "done $(date)"
