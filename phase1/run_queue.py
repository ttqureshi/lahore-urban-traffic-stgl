"""run_queue.py - small helpers shared by the training notebooks (notebooks/0*.ipynb).

A *run* is a dict:
    {"name": "gwn_both_s0",                 # folder results/<name>/ (pass the same --run_name to the trainer)
     "cmd":  ["python", "-m", "models.train", ...],
     "gpu":  0,                             # 0 / 1 = CUDA_VISIBLE_DEVICES; None = CPU only
     "minutes": 80,                         # expected time; a run is not started if it cannot finish before `deadline`
     "done": None}                          # optional callable() -> bool; default: results/<name>/metrics.json exists

run_queues(runs, ...) runs one queue per distinct "gpu" value in parallel (one thread each), the runs of a queue one
after the other. Finished runs are skipped, so re-running a notebook resumes: the trainers continue from
ckpt_last.pt. Each run's console output goes to results/<name>/stdout.txt (the trainers also write their own log.txt).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile


def find_dir(patterns, what):
    """First directory that contains a file matching one of the glob patterns (searched recursively)."""
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError(f"{what} not found (looked for {patterns})")


def prepare_data(src, dst):
    """Copy model_input/ to a local folder and assemble one X.npy from X_part_*.npy (needs models/ on sys.path)."""
    os.makedirs(dst, exist_ok=True)
    have_x = os.path.exists(os.path.join(dst, "X.npy"))
    for f in sorted(os.listdir(src)):
        s, d = os.path.join(src, f), os.path.join(dst, f)
        if not os.path.isfile(s) or f == "desktop.ini" or (have_x and f.startswith("X_part_")):
            continue
        if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s):
            shutil.copy2(s, d)
    if not have_x and glob.glob(os.path.join(dst, "X_part_*.npy")):
        from models.data import assemble_X
        assemble_X(dst, os.path.join(dst, "X.npy.tmp"))
        os.replace(os.path.join(dst, "X.npy.tmp"), os.path.join(dst, "X.npy"))
        for p in glob.glob(os.path.join(dst, "X_part_*.npy")):
            os.remove(p)
    return dst


def free_gb(path):
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def is_done(run, results_dir):
    if run.get("done") is not None:
        return bool(run["done"]())
    d = os.path.join(results_dir, run["name"])
    return os.path.exists(os.path.join(d, "metrics.json"))


def _log_path(run, results_dir):
    return run.get("log") or os.path.join(results_dir, run["name"], "stdout.txt")


def _queue_worker(label, runs, results_dir, cwd, env_extra, deadline, hard_deadline, status, lock, current, on_finish):
    for run in runs:
        name = run["name"]
        if is_done(run, results_dir):
            with lock:
                status[name] = {"queue": label, "status": "skipped (already done)", "minutes": 0.0}
            continue
        if time.time() + 60 * run.get("minutes", 10) > deadline:
            with lock:
                status[name] = {"queue": label, "status": "not started (time guard)", "minutes": 0.0}
            continue
        log = _log_path(run, results_dir)
        os.makedirs(os.path.dirname(log), exist_ok=True)
        env = dict(os.environ, **env_extra, PYTHONUNBUFFERED="1")
        env["CUDA_VISIBLE_DEVICES"] = "" if run.get("gpu") is None else str(run["gpu"])
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, run['cmd']))}\n")
            fh.flush()
            p = subprocess.Popen([str(c) for c in run["cmd"]], cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
            with lock:
                current[label] = (name, log, p)
            killed = False
            while p.poll() is None:
                if time.time() > hard_deadline:
                    p.terminate()
                    try:
                        p.wait(60)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    killed = True
                    break
                time.sleep(2)
        rc = p.wait()
        mins = (time.time() - t0) / 60
        ok = rc == 0 and not killed and is_done(run, results_dir)
        st = "ok" if ok else ("killed (time guard; resumes next session)" if killed else f"FAILED (exit {rc})")
        with lock:
            current.pop(label, None)
            status[name] = {"queue": label, "status": st, "minutes": round(mins, 1)}
        if on_finish is not None:
            try:
                on_finish(run)
            except Exception as e:  # never let a copy error stop the queue
                print(f"[{label}] on_finish error for {name}: {e}", flush=True)
        if killed:
            break


def run_queues(runs, results_dir, cwd, deadline, hard_deadline=None, poll_s=60, tail_lines=3, env_extra=None,
               on_finish=None):
    """Run the queues in parallel; print the last lines of each running log every poll_s seconds.

    deadline      : epoch seconds; a run is only started if now + its "minutes" is before this.
    hard_deadline : epoch seconds; a running process is stopped here (its checkpoint lets it resume later).
    Returns {run name: {"queue", "status", "minutes"}} and writes it to results_dir/queue_status.json.
    """
    hard_deadline = hard_deadline or deadline
    queues = {}
    for r in runs:
        label = "cpu" if r.get("gpu") is None else f"gpu{r['gpu']}"
        queues.setdefault(label, []).append(r)
    status, current, lock = {}, {}, threading.Lock()
    threads = [threading.Thread(target=_queue_worker, daemon=True,
                                args=(lb, q, results_dir, cwd, env_extra or {}, deadline, hard_deadline, status, lock,
                                      current, on_finish)) for lb, q in queues.items()]
    print(f"queues: " + " | ".join(f"{lb}: {[r['name'] for r in q]}" for lb, q in queues.items()), flush=True)
    for t in threads:
        t.start()
    last_print = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(1)
        if time.time() - last_print < poll_s:
            continue
        last_print = time.time()
        with lock:
            cur = dict(current)
        stamp = time.strftime("%H:%M:%S")
        for lb, (name, log, _) in sorted(cur.items()):
            try:
                with open(log, encoding="utf-8", errors="replace") as fh:
                    lines = [ln.rstrip() for ln in fh.readlines() if ln.strip()][-tail_lines:]
            except OSError:
                lines = []
            for ln in lines:
                print(f"{stamp} [{lb} {name}] {ln[:220]}", flush=True)
    for t in threads:
        t.join()
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "queue_status.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(status)
    with open(path, "w") as fh:
        json.dump(old, fh, indent=1)
    print_status(status)
    return status


def print_status(status):
    print(f"\n{'run':34s} {'queue':6s} {'min':>6s}  status")
    for name, s in status.items():
        print(f"{name:34s} {s['queue']:6s} {s['minutes']:6.1f}  {s['status']}")
    bad = [n for n, s in status.items() if s["status"].startswith("FAILED")]
    if bad:
        print("\nFAILED runs (see results/<run>/stdout.txt):", bad)


def run_cmd(cmd, cwd, log=None, env_extra=None, check=True):
    """Run one command in the foreground, streaming its output (and appending it to `log`)."""
    env = dict(os.environ, **(env_extra or {}), PYTHONUNBUFFERED="1")
    print(">>>", " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    fh = open(log, "a", encoding="utf-8") if log else None
    for line in p.stdout:
        print(line, end="", flush=True)
        if fh:
            fh.write(line)
    if fh:
        fh.close()
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {' '.join(map(str, cmd))}")
    return rc


def copy_runs(src_root, dst_root, max_mb=200, overwrite=False):
    """Copy run folders (results/<run>/...) from src_root into dst_root; files over max_mb are skipped.
    Without overwrite, a file is only copied when missing or of a different size."""
    n = 0
    if not os.path.isdir(src_root):
        return 0
    for root, _, files in os.walk(src_root):
        for f in files:
            s = os.path.join(root, f)
            d = os.path.join(dst_root, os.path.relpath(s, src_root))
            if os.path.getsize(s) > max_mb * 1e6 or f == "desktop.ini":
                continue
            if overwrite or not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s):
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s, d)
                n += 1
    return n


def pack_results(results_dir, zip_path, max_mb=200, skip=("ckpt_last.pt",)):
    """Zip results_dir (all runs, tables, figures) except files over max_mb and resume-only checkpoints."""
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(results_dir):
            for f in files:
                p = os.path.join(root, f)
                if f in skip or os.path.getsize(p) > max_mb * 1e6 or os.path.abspath(p) == os.path.abspath(zip_path):
                    continue
                z.write(p, os.path.relpath(p, os.path.dirname(results_dir)))
                n += 1
    print(f"packed {n} files -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")
    return zip_path


def finish(results_dir, data_dir, cwd, segments=None, thresh2=0.5):
    """Extra table at a second congestion threshold for every run, then the aggregate tables and figures."""
    for d in sorted(glob.glob(os.path.join(results_dir, "*", "test_preds.npz"))):
        run_dir = os.path.dirname(d)
        if os.path.exists(os.path.join(run_dir, "metrics.json")) and \
                not os.path.exists(os.path.join(run_dir, f"metrics_t{thresh2:g}.json")):
            run_cmd([sys.executable, "-m", "models.evaluate", run_dir, "--data_dir", data_dir, "--thresh", thresh2],
                    cwd, check=False)
    run_cmd([sys.executable, "-m", "models.aggregate", "--results_dir", results_dir, "--data_dir", data_dir,
             "--segments", segments or "none"], cwd, check=False)
