"""RQ3 scalability benchmark of the Spark ETL (read + clean + aggregate + complete grid + write parquet).

  size sweep   first 1/3/6/12/24/36 months (Yellow + Uber + Lyft), fixed cores
  core sweep   fixed data size, 2/4/8/16/32 cores
Each configuration is repeated; every trial runs in a fresh process (fresh JVM / SparkSession) so runs are independent.
Outputs: outputs/scalability/results.csv, hardware.json
Usage: python src/scalability.py [--sizes 1,3,6,12,24,36] [--cores-fixed 16] [--core-sweep 2,4,8,16,32]
                                 [--core-sweep-months 6] [--repeats 3]
Run it on an otherwise idle allocation with at least max(core-sweep) cores.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd

import config as C

OUTD = os.path.join(C.OUT, "scalability")


def hardware():
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    get = lambda k: next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith(k)), None)
    mem = next((int(l.split()[1]) // 1024 ** 2 for l in open("/proc/meminfo") if l.startswith("MemTotal")), None)
    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0]
    import pyspark
    raw_gb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(C.RAW) for f in fs) / 1e9
    return {"host": platform.node(), "cpu_model": get("Model name"), "node_cpus": get("CPU(s)"),
            "node_mem_gb": mem, "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
            "slurm_mem_mb": os.environ.get("SLURM_MEM_PER_NODE"), "spark": pyspark.__version__, "java": java,
            "python": platform.python_version(), "raw_data_gb": round(raw_gb, 2), "mode": "Spark local[N]",
            "shuffle_partitions": "4 x cores", "driver_memory": "3 GB x cores (min 8)",
            "storage": "parquet on /blue (Lustre)", "timestamp": time.strftime("%F %T")}


def trial(n_months, cores, scratch):
    out = os.path.join(scratch, f"grid_{n_months}_{cores}")
    env = dict(os.environ, SPARK_CORES=str(cores))
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "etl.py"), "--n-months", str(n_months),
                        "--out", out, "--stats", os.path.join(scratch, "stats.csv")],
                       capture_output=True, text=True, env=env)
    wall = time.time() - t0
    shutil.rmtree(out, ignore_errors=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode != 0 or not line:
        raise RuntimeError(p.stderr[-3000:])
    r = json.loads(line[-1][len("RESULT "):])
    r.update(cores=cores, process_seconds=wall)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1,3,6,12,24,36")
    ap.add_argument("--cores-fixed", type=int, default=16)
    ap.add_argument("--core-sweep", default="2,4,8,16,32")
    ap.add_argument("--core-sweep-months", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    json.dump(hardware(), open(os.path.join(OUTD, "hardware.json"), "w"), indent=1)
    scratch = tempfile.mkdtemp(prefix="taxi_scal_", dir=os.environ.get("SPARK_LOCAL_DIR") or None)
    plan = [("size", int(n), a.cores_fixed) for n in a.sizes.split(",") if n] + \
           [("cores", a.core_sweep_months, int(c)) for c in a.core_sweep.split(",") if c]
    res_path = os.path.join(OUTD, "results.csv")
    rows = []
    for rep in range(1, a.repeats + 1):  # interleave repeats so slow drifts in the shared file system spread out
        for sweep, n, c in plan:
            r = trial(n, c, scratch)
            r.update(sweep=sweep, repeat=rep)
            rows.append(r)
            pd.DataFrame(rows).to_csv(res_path, index=False)
            print(f"{sweep:5s} months={n:2d} cores={c:2d} rep={rep} trips={r['input_trips']:,} "
                  f"spark={r['total_seconds']:.1f}s process={r['process_seconds']:.1f}s", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["sweep", "months", "cores"])[["total_seconds", "process_seconds"]].agg(["mean", "std"]).round(1))


if __name__ == "__main__":
    main()
