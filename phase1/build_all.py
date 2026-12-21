"""
build_all.py — build the whole dataset into phase1/output2 with ONE command (the canonical dataset).

    python phase1/build_all.py D:/Lahore/Images/PNG --workers 2          # everything (resumable)
    python phase1/build_all.py --post-only                               # only steps 3-4 (after a finished run)
    python phase1/build_all.py --check-only                              # only step 4

Steps
  1. prepare   make sure <root>/graph (frozen graph + alignment.json), <root>/external/openaq and
               <root>/external/weather/raw exist. If one is missing and phase1/output still has it, it is copied
               (phase1/output itself is only read, never changed). Nothing is rebuilt here.
  2. extract   run_full.py --what both: every screenshot is read ONCE; the shares go to <root>/traffic/ (same
               schema and values as before) and the runs to <root>/traffic_runs/. Resumable per image (an image is
               done only when both files exist); its own log / STATUS / errors are in <root>/traffic/.
               Exit code 2 (some images failed) or 1 (FATAL) stops here: fix, then run the same command again.
  3. post      build_clean_index.py, build_weather.py --offline, build_pm25_zones.py, all with --root <root>.
  4. check     (a) shares in <root>/traffic must be IDENTICAL to the reference copy in <root>/_reference/traffic
               (per-image files of 5 days copied from the first full run); (b) on every image, the length shares
               rebuilt from the runs must equal frac_* (tolerance 1e-4), and the runs must tile every segment.
               Result: <root>/check_report.txt (+ check_per_image.csv).

Progress: <root>/build_STATUS.txt (first line: RUNNING <step> / FINISHED_OK / FAILED / STOPPED) and
<root>/build_log.txt; the output of each post step is in <root>/post_logs/<script>.txt.
Exit codes: 0 ok, 1 failed, 2 extraction finished with errors, 130 stopped by Ctrl+C.
"""
import os, sys, glob, time, shutil, argparse, subprocess, traceback
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "output")
DEFAULT_ROOT = os.path.join(HERE, "output2")
TOL = 1e-4
FRAC = ["frac_observed", "frac_moderate", "frac_heavy", "frac_severe"]
POST = [("build_clean_index.py", []), ("build_weather.py", ["--offline"]), ("build_pm25_zones.py", [])]
ROOT = LOG = STATUS = None


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"{now()}  {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        print(f"!!! could not write {LOG}: {e}", file=sys.stderr)


def status(state, text=""):
    tmp = STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{state}\n\nupdated {now()}\n{text}\n\nlog: {LOG}\n")
    os.replace(tmp, STATUS)


def shout(title, msg):
    bar = "#" * 78
    print(f"\n{bar}\n#  {title}\n#  {msg[:300]}\n#  see {LOG}\n{bar}\n", flush=True)
    if os.name == "nt" and not os.environ.get("RUNFULL_NO_POPUP"):
        code = "import sys, ctypes; ctypes.windll.user32.MessageBoxW(0, sys.argv[2], sys.argv[1], 0x10 | 0x40000)"
        try:
            subprocess.Popen([sys.executable, "-c", code, title, f"{msg}\n\nSee {LOG}"],
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0), close_fds=True)
        except Exception:
            pass


class Failed(Exception):
    pass


# ------------------------------------------------------------------ 1. prepare
def prepare():
    need = [("graph", ["alignment.json", "segments.parquet", "segment_parts.parquet", "lines_static.parquet",
                       "edges_static.parquet", "segments_static.parquet", "adjacency.parquet", "edge_index.npy"]),
            (os.path.join("external", "openaq"), ["locations.csv", "pm25_hourly.parquet"]),
            (os.path.join("external", "weather"), ["raw"])]
    for sub, files in need:
        dst = os.path.join(ROOT, sub)
        if all(os.path.exists(os.path.join(dst, f)) for f in files):
            continue
        src = os.path.join(OLD, sub)
        if not all(os.path.exists(os.path.join(src, f)) for f in files):
            raise Failed(f"{dst} is incomplete and there is no copy in {src} to take it from")
        log(f"copying {src} -> {dst}")
        shutil.copytree(src, dst, dirs_exist_ok=True)
    log("prepare: graph, OpenAQ and weather inputs present in " + ROOT)


# ------------------------------------------------------------------ 2. extract
def extract(a):
    cmd = [sys.executable, os.path.join(HERE, "run_full.py"), a.archive, "--what", "both", "--out", ROOT,
           "--workers", str(a.workers), "--timeout", str(a.timeout)] + (["--days"] + a.days if a.days else [])
    log("extract: " + " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc == 130:
        raise KeyboardInterrupt
    if rc == 2:
        log("extract finished WITH ERRORS (see traffic/run_errors.txt); post steps not run")
        return 2
    if rc != 0:
        raise Failed(f"extraction failed (run_full.py exit code {rc}); see {os.path.join(ROOT, 'traffic', 'run_log.txt')}")
    log("extract: FINISHED_OK")
    return 0


# ------------------------------------------------------------------ 3. post
def post():
    os.makedirs(os.path.join(ROOT, "post_logs"), exist_ok=True)
    for script, extra in POST:
        cmd = [sys.executable, os.path.join(HERE, script), "--root", ROOT] + extra
        out = os.path.join(ROOT, "post_logs", script.replace(".py", ".txt"))
        status("RUNNING post", f"running {script}")
        log(f"post: {' '.join(cmd)}  (output -> {out})")
        t0 = time.time()
        with open(out, "w", encoding="utf-8") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        if rc != 0:
            tail = open(out, encoding="utf-8", errors="replace").read()[-1500:]
            raise Failed(f"{script} failed (exit {rc}); last output:\n{tail}")
        log(f"post: {script} ok ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ 4. check
def check():
    tr_dir, runs_dir = os.path.join(ROOT, "traffic"), os.path.join(ROOT, "traffic_runs")
    lines = []
    # (a) shares identical to the reference copy
    refs = sorted(glob.glob(os.path.join(ROOT, "_reference", "traffic", "*", "*.parquet")))
    n_same = n_missing = 0
    diff = []
    for r in refs:
        f = os.path.join(tr_dir, os.path.basename(os.path.dirname(r)), os.path.basename(r))
        if not os.path.exists(f):
            n_missing += 1
            continue
        x, y = pd.read_parquet(f), pd.read_parquet(r)
        same = (len(x) == len(y) and (x.timestamp.values == y.timestamp.values).all()
                and all(np.array_equal(x[c].values, y[c].values) for c in ["seg_id"] + FRAC))
        n_same += same
        if not same:
            diff.append(os.path.basename(r))
    lines.append(f"(a) shares vs reference copy: {len(refs)} reference images, {n_same} identical, "
                 f"{len(diff)} different, {n_missing} not (yet) extracted")
    if diff:
        lines.append("    different: " + ", ".join(diff[:50]))
    # (b) runs vs shares, every image
    parts = pd.read_parquet(os.path.join(ROOT, "graph", "segment_parts.parquet"))
    seg_len = parts.groupby("seg_id").length_m.sum().values
    per_img = []
    for tf in sorted(glob.glob(os.path.join(tr_dir, "traffic_*.parquet"))):
        day = os.path.basename(tf)[8:18]
        rf = os.path.join(runs_dir, f"runs_{day}.parquet")
        if not os.path.exists(rf):
            per_img.append(dict(day=day, timestamp=None, max_error=np.inf, problem="runs file missing"))
            continue
        t = pd.read_parquet(tf).sort_values(["timestamp", "seg_id"]).reset_index(drop=True)
        r = pd.read_parquet(rf)
        d = r.to_m.astype(np.float64) - r.from_m.astype(np.float64)
        key = [r.timestamp, r.seg_id]
        rs = pd.DataFrame({"frac_observed": d * (r.level > 0), "frac_moderate": d * (r.level == 2),
                           "frac_heavy": d * (r.level == 3), "frac_severe": d * (r.level == 4)}) \
               .groupby(key).sum().reset_index()
        rs = rs.sort_values(["timestamp", "seg_id"]).reset_index(drop=True)
        prob = ""
        if len(rs) != len(t) or not (rs.seg_id.values == t.seg_id.values).all() \
                or not (rs.timestamp.values == t.timestamp.values).all():
            prob = "runs and shares do not cover the same (timestamp, segment) pairs"
            per_img.append(dict(day=day, timestamp=None, max_error=np.inf, problem=prob))
            continue
        L = seg_len[rs.seg_id.values][:, None]
        err = np.abs(rs[FRAC].values / L - t[FRAC].values.astype(np.float64)).max(1)
        # tiling: per (timestamp, segment) runs start at 0, are contiguous and end at the length
        g = r.groupby(key)
        first, last = g.from_m.first().values, g.to_m.last().values.astype(np.float64)
        same = (r.seg_id.values[1:] == r.seg_id.values[:-1]) & (r.timestamp.values[1:] == r.timestamp.values[:-1])
        gaps = int((r.from_m.values[1:][same] != r.to_m.values[:-1][same]).sum())
        tiles_ok = (first == 0).all() and np.abs(last - seg_len[g.seg_id.first().values]).max() < 1e-2 and gaps == 0
        e = pd.DataFrame(dict(timestamp=t.timestamp, err=err)).groupby("timestamp").err.max()
        for ts, v in e.items():
            per_img.append(dict(day=day, timestamp=ts, max_error=v, problem="" if tiles_ok else "tiling broken"))
    pi = pd.DataFrame(per_img)
    pi.to_csv(os.path.join(ROOT, "check_per_image.csv"), index=False)
    bad = pi[(pi.max_error > TOL) | (pi.problem != "")]
    lines.append(f"(b) runs vs shares: {len(pi)} images checked, max error {pi.max_error.max():.2e} "
                 f"(tolerance {TOL}); images above tolerance or with a problem: {len(bad)}")
    if len(bad):
        lines.append(bad.head(50).to_string(index=False))
    text = "\n".join(lines)
    with open(os.path.join(ROOT, "check_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"checked {now()}\n{text}\n")
    for l in lines:
        log("check: " + l)
    if diff or len(bad):
        raise Failed("self-check failed:\n" + text)


def main():
    global ROOT, LOG, STATUS
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("archive", nargs="?", help="folder with one sub-folder of PNGs per day")
    ap.add_argument("--out", default=DEFAULT_ROOT, help="dataset root (default phase1/output2)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--days", nargs="*", help="only these days (testing; post steps then see only these days)")
    ap.add_argument("--post-only", action="store_true", help="skip extraction: post steps + check")
    ap.add_argument("--check-only", action="store_true", help="only the self-check")
    a = ap.parse_args()
    ROOT = os.path.abspath(a.out)
    if ROOT == os.path.abspath(OLD):
        sys.exit("build_all never writes into phase1/output")
    os.makedirs(ROOT, exist_ok=True)
    LOG, STATUS = os.path.join(ROOT, "build_log.txt"), os.path.join(ROOT, "build_STATUS.txt")
    log(f"BUILD args: {' '.join(sys.argv[1:])}; root {ROOT}")
    try:
        if not (a.post_only or a.check_only):
            if not a.archive:
                sys.exit("give the archive folder (e.g. D:/Lahore/Images/PNG), or --post-only / --check-only")
            status("RUNNING prepare")
            prepare()
            status("RUNNING extract", f"progress: {os.path.join(ROOT, 'traffic', 'run_STATUS.txt')}")
            if extract(a) == 2:
                status("FINISHED_WITH_ERRORS", "extraction finished with errors; post steps NOT run. Fix the "
                       "cause (traffic/run_errors.txt) and run the same command again.")
                shout("Dataset build: extraction finished WITH ERRORS", "post steps not run; rerun the same command")
                sys.exit(2)
        if not a.check_only:
            post()
        status("RUNNING check")
        check()
    except KeyboardInterrupt:
        log("STOPPED by user")
        status("STOPPED", "run the same command again to resume")
        sys.exit(130)
    except SystemExit:
        raise
    except BaseException as e:
        msg = str(e) if isinstance(e, Failed) else f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        log("FAILED " + msg)
        status("FAILED", msg + "\n\nFix the cause; then rerun the same command (finished images are skipped), "
               "or only the post steps with: python phase1/build_all.py --post-only")
        shout("Dataset build FAILED", msg)
        sys.exit(1)
    status("FINISHED_OK", open(os.path.join(ROOT, "check_report.txt"), encoding="utf-8").read())
    log("BUILD FINISHED_OK")
    print("\n" + "#" * 78 + "\n#  DATASET BUILD FINISHED OK\n" + "#" * 78)


if __name__ == "__main__":
    main()
