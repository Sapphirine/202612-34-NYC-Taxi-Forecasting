#!/bin/bash
# End-to-end pipeline. Run inside an allocation with >= 32 cores / 128 GB, e.g.
#   srun -A YOUR_SLURM_ACCOUNT -p hpg-dev -N1 -c 32 --mem=128G -t 12:00:00 bash slurm/run_all.sh
# or as a CPU-pool task (8 slots = 32 cores):
#   POOL_DIR=queue/cpupool python3 queue/pool.py add 8 taxi_all -- bash slurm/run_all.sh
# The scalability benchmark (src/scalability.py) should run separately on an otherwise idle node.
set -euo pipefail
cd /path/to/workdir/taxi
source slurm/env.sh
export SPARK_CORES=${SPARK_CORES:-${SLURM_CPUS_PER_TASK:-32}}
echo "start $(date) on $(hostname), Spark cores $SPARK_CORES"
bash scripts/download_data.sh data/raw          # ~19 GB, skips files already downloaded
python src/weather.py                           # Open-Meteo hourly weather
python src/etl.py                               # 36 months -> data/processed/hourly + cleaning stats
python src/zones.py                             # zone info (CRZ), adjacency, GeoJSON
python src/features.py                          # data/processed/features
python src/policy.py                            # congestion pricing analysis
python src/cross_signal.py                      # why cross-platform features add little
for s in yellow uber lyft; do
  python src/models.py rq1 --service $s         # B1/B2/LR/GBT + ablations, Sep-Dec 2024
  python src/models.py rq2 --service $s         # 2025: frozen vs monthly retrained
  python src/xgb_models.py --service $s         # XGBoost on Spark (main model), Sep-Dec 2024 + 2025 frozen
done
python src/intervals.py                         # conformal prediction intervals
python src/evaluate.py
python src/export_site.py                       # project website (site/index.html)
echo "done $(date)"
