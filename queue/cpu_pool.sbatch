#!/bin/bash
#SBATCH -J taxi_cpupool
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --qos=YOUR_SLURM_ACCOUNT-b
#SBATCH -p hpg-default,hpg-milan
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH -t 4-00:00:00
#SBATCH -o /path/to/workdir/taxi/queue/logs/taxi_cpupool_%j.out
# taxi (EECS E6893) 的 CPU 作业池（用户 2026-11-24："申请一个cpu pool"）。burst QOS：无 GPU，不占组的 investment 配额。
# 沿用 video_austim / inductive_reasoning 的 pool 思路：queue/pool.py 管 queue/cpupool/queue.txt；
# 8 个槽位 c0..c7（每槽约 4 核 / 16G），任务的 "gpus" 数 = 占用槽位数（Spark 用 local[槽位数×4]）。
# 加任务：POOL_DIR=queue/cpupool python3 queue/pool.py add <slots> <name> -- <command...>
# 查看：  POOL_DIR=queue/cpupool python3 queue/pool.py ls
# 按用户对 CPU 池的习惯保留：启动时队列为空也不退出（IDLE_MIN 默认 5760 分钟 = 整个作业时长）。
set -uo pipefail
B=/path/to/workdir/taxi
export POOL_DIR=$B/queue/cpupool
END=$(squeue -j $SLURM_JOB_ID -h -o %e)
export POOL_END=$(date -d "$END" +%s 2>/dev/null || echo 0)
echo "taxi_cpupool job $SLURM_JOB_ID on $(hostname), ends $END $(date)"
cd $B
python3 $B/queue/pool.py work --gpus $(seq -s, -f "c%g" 0 7) --idle-min ${IDLE_MIN:-5760}
echo "taxi_cpupool done $(date)"
