"""SparkSession factory for single-node local mode (fixed, reproducible configuration)."""
import os
import tempfile
import time

os.environ["TZ"] = "UTC"  # keep Python-side datetime <-> Spark timestamp conversions free of local-time shifts
time.tzset()

from pyspark.sql import SparkSession

from config import spark_cores


def get_spark(app, cores=None, mem_gb=None, shuffle_partitions=None):
    cores = cores or spark_cores()
    mem_gb = mem_gb or int(os.environ.get("SPARK_MEM_GB", max(8, cores * 3)))
    shuffle_partitions = shuffle_partitions or int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", cores * 4))
    local_dir = os.environ.get("SPARK_LOCAL_DIR") or os.environ.get("TMPDIR") or tempfile.gettempdir()
    spark = (
        SparkSession.builder.appName(app)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", f"{mem_gb}g")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")  # TLC timestamps are naive NYC wall-clock time
        .config("spark.local.dir", local_dir)
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.sql.parquet.int96RebaseModeInRead", "CORRECTED")
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.extraJavaOptions", "-Xss64m")  # deep GBT task closures
        .config("spark.executor.extraJavaOptions", "-Xss64m")
        .config("spark.driver.maxResultSize", "8g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    # GBT checkpoints its intermediate RDDs every checkpointInterval (10) iterations; without a checkpoint dir the
    # lineage grows with every tree and task serialization overflows the stack
    spark.sparkContext.setCheckpointDir(os.path.join(local_dir, f"spark_ckpt_{os.getpid()}"))
    return spark


def ts_lit(dt):
    """Timestamp literal from a naive datetime, independent of any local timezone."""
    from pyspark.sql import functions as F
    return F.to_timestamp(F.lit(dt.strftime("%Y-%m-%d %H:%M:%S")))
