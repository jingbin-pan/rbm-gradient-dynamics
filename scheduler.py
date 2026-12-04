"""Job queue used by run_figure1.py, run_figure2.py and run_figure3.py.

A job is one run of a worker script; it writes one JSON file into results/. The jobs run as separate single-threaded
processes, the longest first. A job whose result file exists is skipped, so a launch script can be interrupted and
started again; a job that fails is tried once more.

Options of the launch scripts (--workers or --cores is required, except with --dry)
  --workers W      number of jobs running at a time (at most the number of physical CPU cores)
  --cores LIST     pin the jobs to these CPU cores, one job per core, e.g. 0-39 or 0-9,20-29 (Linux, uses taskset)
  --only REGEX     only the jobs whose name matches, e.g. "_m50_" or "_k(4|6)_"
  --dry            list the jobs with their estimated cost and start nothing

Logs: logs/<name>/queue.log and logs/<name>/jobs/<job>.log. Creating the file logs/<name>/STOP lets the running jobs
finish and starts no more; Ctrl-C terminates them. The cost estimates are rough fits to the run times on the
40-core workstation used for the paper; they only set the order of the jobs and the totals printed at the start.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import config as cf

POLL_SECONDS = 5


# ----------------------------------------------------------------------------- cost estimates (seconds per run)
def onestep_seconds(m, n):
    """A run of worker_onestep.py: N_MAX[m] chains of 5 sweeps with n hidden units, and the loss for every N."""
    C = 8.0e-9 * (0.75 + 0.25 * m / 100)
    Nmax = cf.N_MAX[m]
    return (Nmax * n * (cf.GLAUBER_SWEEPS_ONESTEP * m + 3) + len(cf.n_samples(m)) * cf.EVAL * n) * C


def cngd_seconds(L, k, N, ais):
    """A run of worker_cngd.py: the chains, the loss, the least squares problems and, if `ais`, the KL diagnostic."""
    C = 5.6e-9 * (0.75 + 0.25 * L * L / 49)
    m, n, T = L * L, k ** 3, cf.S_PARAM * k
    nT = n * T
    chains = max(N, cf.MIN_CHAINS)
    sampling = chains * nT * (cf.SWEEPS_BURN * m + T * cf.SWEEPS_STEP * m)
    diagnostic = cf.AIS_CHAINS * nT * ((2 * cf.S_PARAM + 1) * 2 * cf.SWEEPS_ANCH * m + 2 * cf.SWEEPS_UNIF * m)
    evals = (T + 1) * (cf.EVAL + chains) * nT
    return (sampling + (diagnostic if ais else 0) + evals) * C + T * 40.0 * (N / 8000) ** 3


# ----------------------------------------------------------------------------- the jobs
# A job is a dict with: name; script and args (the worker and its arguments; the path `out` is appended); out (the
# result file; the job is skipped if it exists); needs (files that have to exist before the job can start); env
# (extra environment variables for the worker); est (estimated seconds).
def onestep_job(m, mu, n, trial):
    """One run of Algorithm 1 for all sample sizes up to N_MAX[m] (worker_onestep.py)."""
    name = f"onestep_m{m}_mu{mu}_n{n}_t{trial}"
    return dict(name=name, script="worker_onestep.py", args=[m, mu, n, trial],
                out=os.path.join(cf.RDIR, "onestep", name + ".json"),
                needs=[cf.onestep_target_path(m, mu)], env={}, est=onestep_seconds(m, n))


def onestep_ext_job(m, mu, n, trial, N_new):
    """The continuation of the run onestep_job(m, mu, n, trial) to N_new samples (worker_onestep_ext.py); it waits
    for the result file of that run."""
    name = f"onestep_m{m}_mu{mu}_n{n}_t{trial}"
    return dict(name=name + "_ext", script="worker_onestep_ext.py", args=[m, mu, n, trial, N_new],
                out=os.path.join(cf.RDIR, "onestep_ext", name + ".json"),
                needs=[cf.onestep_target_path(m, mu), os.path.join(cf.RDIR, "onestep", name + ".json")],
                env={}, est=2 * onestep_seconds(m, n))


def cngd_job(L, mu, k, N, trial):
    """One run of Algorithm 2 (worker_cngd.py), with or without the KL diagnostic as in the stored runs."""
    name = f"cngd_L{L}_mu{mu}_k{k}_N{N}_t{trial}"
    ais = cf.kl_diagnostic(k, N)
    return dict(name=name, script="worker_cngd.py", args=[L, mu, k, N, trial],
                out=os.path.join(cf.RDIR, "cngd", name + ".json"),
                needs=[cf.cngd_target_path(L, mu)], env={} if ais else {"CNGD_NO_AIS": "1"},
                est=cngd_seconds(L, k, N, ais))


# ----------------------------------------------------------------------------- the queue
def parse_cores(spec):
    """'0-9,20-29' -> [0, ..., 9, 20, ..., 29]"""
    cores = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        cores += list(range(int(first), int(last or first) + 1))
    if not cores or len(set(cores)) != len(cores):
        raise SystemExit(f"--cores {spec}: not a list of distinct cores")
    return cores


def ready(job):
    return all(os.path.exists(path) for path in job["needs"])


def run(name, jobs):
    """Run the jobs. `name` is the name of the log folder under logs/. Returns True if every job has its result."""
    ap = argparse.ArgumentParser(description="Options of the job queue (see scheduler.py).")
    ap.add_argument("--workers", type=int, help="number of jobs running at a time")
    ap.add_argument("--cores", help="pin the jobs to these CPU cores, e.g. 0-39 (Linux)")
    ap.add_argument("--only", help="run only the jobs whose name matches this regular expression")
    ap.add_argument("--dry", action="store_true", help="list the jobs and start nothing")
    opt = ap.parse_args()
    cores = parse_cores(opt.cores) if opt.cores else None
    if cores and not shutil.which("taskset"):
        raise SystemExit("--cores needs the taskset command (Linux)")

    if opt.only:
        jobs = [j for j in jobs if re.search(opt.only, j["name"])]
    pending = sorted((j for j in jobs if not os.path.exists(j["out"])), key=lambda j: -j["est"])
    print(f"{name}: {len(jobs)} jobs, {len(jobs) - len(pending)} done before, {len(pending)} to run"
          + (f": about {sum(j['est'] for j in pending) / 3600:.0f} core-hours, the longest job about "
             f"{pending[0]['est'] / 3600:.1f} h" if pending else ""), flush=True)
    if opt.dry:
        try:
            for j in pending:
                print(f"  {j['name']:<44} about {j['est'] / 3600:7.2f} h"
                      + ("" if ready(j) else "   (waits for an input file)"))
            sys.stdout.flush()
        except BrokenPipeError:                               # the listing was piped into `head` or the like
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return True
    if not opt.workers and not cores:
        raise SystemExit("give --workers W (the number of runs at a time; at most the number of physical CPU cores) "
                         "or --cores LIST")
    workers = opt.workers or len(cores)
    slots = (cores or list(range(workers)))[:workers]        # a slot is a core (with --cores) or just a number
    missing = sorted({path for j in pending for path in j["needs"]
                      if path.startswith(cf.TDIR) and not os.path.exists(path)})
    if missing:
        raise SystemExit("missing target files (run `python targets.py` first):\n  " + "\n  ".join(missing))
    if not pending:
        return True

    log_dir = os.path.join(cf.LDIR, name)
    os.makedirs(os.path.join(log_dir, "jobs"), exist_ok=True)
    stop_file = os.path.join(log_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)
    queue_log = open(os.path.join(log_dir, "queue.log"), "a")

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
        print(line, flush=True)
        queue_log.write(line + "\n")
        queue_log.flush()

    # CNGD_NO_AIS and SMOKE change what worker_cngd.py computes, so they are not inherited from the environment of
    # the launch script; a job sets them itself where needed (job["env"]).
    env = {key: value for key, value in os.environ.items() if key not in ("CNGD_NO_AIS", "SMOKE")}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    running = {}                                              # slot -> (job, process, start time, log file of the job)
    done, failed, retried = 0, [], set()
    start, stopping = time.time(), False
    log(f"{len(pending)} jobs to run, {len(slots)} at a time" + (f", pinned to the cores {opt.cores}" if cores else ""))
    try:
        while pending or running:
            # collect the jobs that have ended
            for slot, (job, process, t0, job_log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                job_log.close()
                del running[slot]
                if code == 0 and os.path.exists(job["out"]):
                    done += 1
                    log(f"done   {job['name']} in {(time.time() - t0) / 3600:.2f} h; "
                        f"{done} done, {len(running)} running, {len(pending)} waiting")
                elif job["name"] not in retried:
                    retried.add(job["name"])
                    pending.insert(0, job)
                    log(f"FAILED {job['name']} (exit code {code}) -> one more try")
                else:
                    failed.append(job["name"])
                    log(f"FAILED {job['name']} (exit code {code}) again -> given up; "
                        f"see logs/{name}/jobs/{job['name']}.log")
            # start jobs on the free slots: each time the longest pending job whose input files exist
            stopping = os.path.exists(stop_file)
            while not stopping and len(running) < len(slots):
                index = next((i for i, j in enumerate(pending) if ready(j)), None)
                if index is None:
                    break
                job = pending.pop(index)
                slot = next(s for s in slots if s not in running)
                cmd = [cf.PY, "-u", os.path.join(cf.HERE, job["script"]), *map(str, job["args"]), job["out"]]
                if cores:
                    cmd = ["taskset", "-c", str(slot)] + cmd
                job_log = open(os.path.join(log_dir, "jobs", job["name"] + ".log"), "a")
                process = subprocess.Popen(cmd, stdout=job_log, stderr=subprocess.STDOUT, env=dict(env, **job["env"]),
                                           cwd=cf.HERE)
                running[slot] = (job, process, time.time(), job_log)
                log(f"start  {job['name']} (about {job['est'] / 3600:.2f} h)")
            if not running:
                break                                         # nothing is running and nothing more can be started
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        for job, process, t0, job_log in running.values():
            process.terminate()
        log(f"interrupted: {len(running)} running jobs terminated")
        raise SystemExit(1)
    log(f"finished: {done} done, {len(failed)} failed, {len(pending)} not started, {(time.time() - start) / 3600:.1f} h")
    if pending and not stopping:
        log("not started, because an input file is missing (the run they continue failed or is not in the list): "
            + ", ".join(j["name"] for j in pending[:5]) + (" ..." if len(pending) > 5 else ""))
    queue_log.close()
    return not failed and not pending
