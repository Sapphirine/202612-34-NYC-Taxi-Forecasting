# Source in every job: modules + venv for the taxi project
module load python/3.11 >/dev/null 2>&1
module load java/17 >/dev/null 2>&1
export PATH=/path/to/workdir/pyenvs/taxi/bin:$PATH
export PYSPARK_PYTHON=/path/to/workdir/pyenvs/taxi/bin/python
export SPARK_LOCAL_DIR=${TMPDIR:-/tmp}
