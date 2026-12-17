"""A GPU job that runs a task list (user 2026-10-26: one allocation, tasks run back to back; the order is the user's;
any task can be paused for another; no idle GPUs: the job ends when there is nothing left to run).

Files in the pool directory (default runs/pool):
  queue.txt     pending tasks in order, one per line: "<gpus> <name> [after=<task>[,<task>]] <shell command>" ("#" lines
                are comments). after=: the task starts only once those tasks are done (history.txt); if one of them
                failed, the task fails too. Several pool jobs may serve the same queue (one worker each).
                Edit it with the commands below (they take the lock); the worker always starts the FIRST line, once
                that many GPUs are free (strict order: a later task never jumps ahead, except over tasks still waiting
                for the tasks they run after).
  running_<job>.json  the tasks each worker runs now (name, gpus, pid, start, log)
  history.txt   one line per finished / failed / paused task (exit code, minutes)
  logs/<name>.log   each task's output
Commands (any login node shell):
  python3 runs/pool.py add <gpus> <name> [--after a,b] -- <command...> [--front]   append (or put first)
  python3 runs/pool.py ls                                          running and pending tasks
  python3 runs/pool.py pause <name> [--back]    stop a running task and put it back first (or last) in the queue
  python3 runs/pool.py rm <name>                drop a pending task
  python3 runs/pool.py mv <name> <position>     move a pending task (1 = first)
Worker (inside the job, runs/gpu_pool.sbatch): python3 runs/pool.py work --gpus 0,1,2,3 [--idle-min 20]
  Each task runs as `bash -c <command>` from inductive_reasoning/, in its own process group, with CUDA_VISIBLE_DEVICES
  set to its GPUs and SLURM_JOB_ID unset (the job scripts then derive ports and temp dirs from their own pid, so
  tasks running side by side do not collide). Pausing sends SIGTERM to the task's process group, SIGKILL after 60 s.
  The worker exits when the queue is empty and no task has run for --idle-min minutes, or 10 minutes before the
  job's end (it then pauses the running tasks back into the queue).
"""
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
POOL = os.environ.get("POOL_DIR", os.path.join(B, "queue", "pool"))
os.makedirs(os.path.join(POOL, "logs"), exist_ok=True)
Q, HIST, LOCK, CTL = (os.path.join(POOL, f) for f in ("queue.txt", "history.txt", ".lock", "control.txt"))
WID = os.environ.get("SLURM_JOB_ID") or str(os.getpid())  # this worker's id (its running file)
RUN = os.path.join(POOL, f"running_{WID}.json")


class locked:
    def __enter__(self):
        self.f = open(LOCK, "a+")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def read_queue():
    if not os.path.exists(Q):
        return []
    out = []
    for line in open(Q):
        s = line.strip()
        if s and not s.startswith("#"):
            g, name, cmd = s.split(None, 2)
            after = []
            if cmd.startswith("after="):
                dep, cmd = cmd.split(None, 1)
                after = [x for x in dep[len("after="):].split(",") if x]
            out.append({"gpus": int(g), "name": name, "cmd": cmd, "after": after})
    return out


def write_queue(tasks):
    keep = [line.rstrip("\n") for line in open(Q)] if os.path.exists(Q) else []
    comments = [x for x in keep if x.strip().startswith("#")]
    with open(Q + ".tmp", "w") as f:
        for c in comments:
            f.write(c + "\n")
        for t in tasks:
            dep = f"after={','.join(t['after'])} " if t.get("after") else ""
            f.write(f"{t['gpus']} {t['name']} {dep}{t['cmd']}\n")
    os.replace(Q + ".tmp", Q)


def read_running():
    """The tasks running in every worker of this pool (each with its worker's job id)."""
    out = []
    for f in sorted(os.listdir(POOL)):
        if f.startswith("running_") and f.endswith(".json"):
            try:
                rs = json.load(open(os.path.join(POOL, f)))
            except (OSError, ValueError):
                continue
            out += [dict(r, job=f[len("running_"):-len(".json")]) for r in rs]
    return out


def write_running(r):
    json.dump(r, open(RUN + ".tmp", "w"), indent=1)
    os.replace(RUN + ".tmp", RUN)


def task_status():
    """name -> 'done' | 'failed', the latest outcome of each finished task (history.txt)."""
    st = {}
    if os.path.exists(HIST):
        for line in open(HIST):
            w = line.split()
            if len(w) >= 4 and w[2] in ("done", "FAILED"):
                st[w[3].rstrip(":")] = "done" if w[2] == "done" else "failed"
    return st


def hist(msg):
    with open(HIST, "a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")


# ---------------------------------------------------------------- commands
def cmd_add(argv):
    front = "--front" in argv
    argv = [a for a in argv if a != "--front"]
    after = []
    if "--after" in argv[:argv.index("--") if "--" in argv else len(argv)]:
        i = argv.index("--after")
        after = [x for x in argv[i + 1].split(",") if x]
        argv = argv[:i] + argv[i + 2:]
    g, name = int(argv[0]), argv[1]
    cmd = " ".join(shlex.quote(a) for a in argv[argv.index("--") + 1:]) if "--" in argv else " ".join(argv[2:])
    with locked():
        q = read_queue()
        if any(t["name"] == name for t in q) or any(t["name"] == name for t in read_running()):
            sys.exit(f"a task named {name} exists already")
        t = {"gpus": g, "name": name, "cmd": cmd, "after": after}
        write_queue([t] + q if front else q + [t])
    print(f"added {name} ({g} GPU{'s' if g > 1 else ''}){' first' if front else ''}"
          f"{' after ' + ','.join(after) if after else ''}")


def cmd_ls(_):
    with locked():
        run, q = read_running(), read_queue()
    now = time.time()
    print("running:" if run else "running: none")
    for r in run:
        print(f"  {r['name']:24s} job {r.get('job', '?')}  GPUs {r['gpus']}  {int((now - r['start']) / 60)} min  log {r['log']}")
    print("pending:" if q else "pending: none")
    for i, t in enumerate(q, 1):
        dep = f"after {','.join(t['after'])}  " if t.get("after") else ""
        print(f"  {i:2d}. {t['name']:24s} {t['gpus']} GPU  {dep}{t['cmd'][:100]}")


def cmd_pause(argv):
    back = "--back" in argv
    name = [a for a in argv if a != "--back"][0]
    with locked():
        if not any(r["name"] == name for r in read_running()):
            sys.exit(f"{name} is not running")
        with open(CTL, "a") as f:
            f.write(f"pause {name} {'back' if back else 'front'} {int(time.time())}\n")
    print(f"pause of {name} requested (the worker acts within ~20 s)")


def cmd_rm(argv):
    with locked():
        q = read_queue()
        if not any(t["name"] == argv[0] for t in q):
            sys.exit(f"{argv[0]} is not pending")
        write_queue([t for t in q if t["name"] != argv[0]])
    print(f"removed {argv[0]}")


def cmd_mv(argv):
    name, pos = argv[0], int(argv[1])
    with locked():
        q = read_queue()
        t = [x for x in q if x["name"] == name]
        if not t:
            sys.exit(f"{name} is not pending")
        q = [x for x in q if x["name"] != name]
        q.insert(max(0, pos - 1), t[0])
        write_queue(q)
    print(f"moved {name} to position {pos}")


# ---------------------------------------------------------------- worker
def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(60):
        time.sleep(1)
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def work(argv):
    gpus = argv[argv.index("--gpus") + 1].split(",")
    # once the queue is empty and nothing runs, the job ends after --idle-min minutes (20: time to add a task; user
    # 2026-10-26 "等20分钟是合理的")
    idle_min = float(argv[argv.index("--idle-min") + 1]) if "--idle-min" in argv else 20.0
    end = float(os.environ.get("POOL_END", "0"))  # epoch seconds of the job's end (gpu_pool.sbatch)
    procs = {}  # name -> (Popen, task)
    last_busy = time.time()
    hist(f"worker {WID} start on GPUs {','.join(gpus)}")
    write_running([])
    while True:
        with locked():
            # pause requests
            reqs = [line.split() for line in open(CTL) if line.strip()] if os.path.exists(CTL) else []
            mine = [r for r in reqs if len(r) >= 3 and r[1] in procs]
            rest = [r for r in reqs if r not in mine and len(r) >= 4 and time.time() - float(r[3]) < 600]
            if reqs:  # keep the requests for another worker's tasks (for 10 minutes)
                with open(CTL + ".tmp", "w") as f:
                    f.writelines(" ".join(r) + "\n" for r in rest)
                os.replace(CTL + ".tmp", CTL)
            q = read_queue()
            for _, name, where, *_ts in mine:
                if name in procs:
                    p, t = procs.pop(name)
                    kill_group(p.pid)
                    q = [t] + q if where == "front" else q + [t]
                    hist(f"paused {name} ({where} of the queue) after {int((time.time() - t['start']) / 60)} min")
            # finished tasks
            for name in list(procs):
                p, t = procs[name]
                if p.poll() is not None:
                    procs.pop(name)
                    hist(f"{'done' if p.returncode == 0 else 'FAILED'} {name} exit {p.returncode} after "
                         f"{int((time.time() - t['start']) / 60)} min  log {t['log']}")
            # near the job's end: put the running tasks back first in the queue and stop
            if end and time.time() > end - 600:
                for name in list(procs):
                    p, t = procs.pop(name)
                    kill_group(p.pid)
                    q = [t] + q
                    hist(f"job ending: {name} put back first in the queue")
                write_queue([{k: t.get(k, []) for k in ("gpus", "name", "cmd", "after")} for t in q])
                write_running([])
                hist(f"worker {WID} stop (job time limit)")
                os.remove(RUN)
                return
            # start the first task while it fits (strict order)
            used = {g for _, t in procs.values() for g in t["gpus_used"]}
            free = [g for g in gpus if g not in used]
            st = task_status()
            for t in [t for t in q if any(st.get(d) == "failed" for d in t.get("after", []))]:
                q.remove(t)
                hist(f"FAILED {t['name']}: a task it runs after failed ({','.join(t['after'])})")
            while q and q[0]["gpus"] > len(gpus):  # can never fit this job
                t = q.pop(0)
                hist(f"FAILED {t['name']}: needs {t['gpus']} GPUs, the job has {len(gpus)}")
            # order: the first task whose dependencies are done starts once its GPUs are free; a later task never jumps
            # ahead of it (tasks still waiting for their dependencies are passed over)
            while True:
                ready = [i for i, x in enumerate(q) if all(st.get(d) == "done" for d in x.get("after", []))]
                if not ready or q[ready[0]]["gpus"] > len(free):
                    break
                if q[ready[0]]["gpus"] > len(gpus):
                    break
                t = dict(q.pop(ready[0]))
                t["gpus_used"], free = free[:t["gpus"]], free[t["gpus"]:]
                t["log"] = os.path.join(POOL, "logs", f"{t['name']}.log")
                t["start"] = time.time()
                env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_JOB_ID")}
                env["CUDA_VISIBLE_DEVICES"] = ",".join(t["gpus_used"])
                env["POOL_TASK"] = t["name"]
                log = open(t["log"], "a")
                log.write(f"==== {time.strftime('%F %T')} start on GPUs {env['CUDA_VISIBLE_DEVICES']}: {t['cmd']}\n")
                log.flush()
                p = subprocess.Popen(["bash", "-c", t["cmd"]], cwd=B, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                procs[t["name"]] = (p, t)
                hist(f"start {t['name']} on GPUs {env['CUDA_VISIBLE_DEVICES']}")
            write_queue([{k: t.get(k, []) for k in ("gpus", "name", "cmd", "after")} for t in q])
            write_running([{"name": n, "gpus": ",".join(t["gpus_used"]), "pid": p.pid, "start": t["start"],
                            "log": t["log"]} for n, (p, t) in procs.items()])
        if procs:
            last_busy = time.time()
        elif time.time() - last_busy > idle_min * 60:
            hist(f"worker {WID} stop: nothing to run for {idle_min:g} min (GPUs released)")
            with locked():
                os.remove(RUN)
            return
        time.sleep(20)


if __name__ == "__main__":
    cmds = {"add": cmd_add, "ls": cmd_ls, "pause": cmd_pause, "rm": cmd_rm, "mv": cmd_mv, "work": work}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
