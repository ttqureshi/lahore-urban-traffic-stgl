"""
run_full.py — run extract_traffic.py over the whole archive, resumably, with a progress log.

The reading method is extract_traffic.py, unchanged. This wrapper only adds what a many-hour unattended run needs:
  * an unreadable / failing image is logged (one line in run_log.txt, full traceback in run_errors.txt) and
    skipped, the run keeps going;
  * a worker process that dies hard (out of memory, crash, killed) is detected (BrokenProcessPool), logged,
    the pool is rebuilt and the images that were in flight are retried once (alone); an image that breaks the
    pool twice is marked failed. An image that takes longer than --timeout minutes is logged as TIMEOUT and
    skipped. The run never waits silently: a HEARTBEAT line is logged when nothing finished for 5 minutes;
  * if the archive folder disappears (USB drive unplugged), or after 20 failures in a row, or when the output
    disk is almost full, the run stops with FATAL, lets in-flight work finish and exits non-zero;
  * any crash of the main process is written to run_log.txt as FATAL + traceback (exit code 1);
  * Ctrl+C logs "STOPPED by user"; the run is resumable;
  * per-image parquets are written atomically (tmp file + rename), so a sleep / crash / kill mid-write cannot
    leave a broken file that a resumed run would then skip (leftover .tmp files are deleted at start);
  * when every image of a day is done, traffic_<day>.parquet is written and timestamps.parquet is rebuilt;
  * run_STATUS.txt always says RUNNING / FINISHED_OK / FINISHED_WITH_ERRORS / FAILED / STOPPED (+ progress, ETA);
  * on FATAL or errors a banner is printed and a Windows message box pops up;
  * keeps Windows from sleeping while it runs; workers run at below-normal priority.

Resume = run the same command again (images that already have a parquet are skipped):
    python phase1/run_full.py D:/Lahore/Images/PNG --workers 2 [--days 2025-07-09 ...]

--what both  drives extract_runs.py instead: ONE pass per image writes the shares (same as extract_traffic.py) AND
the runs (where along each segment each colour was), into a dataset root (default phase1/output2, never
phase1/output):  <root>/traffic/ (per-day folders, traffic_<day>.parquet, timestamps.parquet, run_log.txt,
run_STATUS.txt, run_errors.txt) and <root>/traffic_runs/ (per-day folders, runs_<day>.parquet). The frozen graph is
read from <root>/graph. An image counts as done only when BOTH of its files exist. Usually called by build_all.py:
    python phase1/run_full.py D:/Lahore/Images/PNG --what both --out phase1/output2 --workers 2

Exit codes: 0 = all fine, 1 = FAILED (FATAL), 2 = finished with errors, 130 = stopped by Ctrl+C.

Testing only (hidden options / env vars):
    --out DIR                  write all outputs (parquets, log, status) to DIR instead of phase1/output/traffic
    RUNFULL_NO_POPUP=1         do not show the message box (the code path still runs, it logs instead)
    RUNFULL_POPUP_FILE=path    the popup helper process writes its message to this file instead of showing it
    RUNFULL_TEST_CRASH=name    the worker calls os._exit(1) when it gets the image with this file name
    RUNFULL_TEST_HANG=name     the worker sleeps forever on the image with this file name (use a small --timeout)
"""
import os, sys, glob, json, time, argparse, traceback, shutil, signal, subprocess, platform
from collections import defaultdict, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_traffic as et
import extract_runs
MODULES = {"traffic": et, "both": extract_runs}   # --what: which extraction module the run drives
WHAT = "traffic"
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool

MAX_CONSECUTIVE_ERRORS = 20
STATUS_EVERY = 50              # images
HEARTBEAT_S = 300              # log a HEARTBEAT line if nothing finished for this long
MIN_FREE_GB_START = 1.0
MIN_FREE_GB_RUN = 0.5
STATIC_FILES = ["lines_static.parquet", "edges_static.parquet", "segment_parts.parquet", "segments.parquet"]

LOG = ERRS = STATUS = None     # set in set_out_dir()


def set_out_dir(d):
    global LOG, ERRS, STATUS
    et.TRAFFIC = d
    LOG = os.path.join(d, "run_log.txt")
    ERRS = os.path.join(d, "run_errors.txt")
    STATUS = os.path.join(d, "run_STATUS.txt")


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log(msg):
    line = f"{now()}  {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:                                   # never let logging itself kill the run silently
        print(f"!!! could not write to {LOG}: {e}", file=sys.stderr, flush=True)


def log_traceback(path, tb, kind="ERROR"):
    try:
        with open(ERRS, "a", encoding="utf-8") as f:
            f.write(f"===== {now()}  {kind}  {path}\n{tb.rstrip()}\n\n")
    except Exception as e:
        print(f"!!! could not write to {ERRS}: {e}", file=sys.stderr, flush=True)


def write_status(state, summary):
    text = f"{state}\n\nupdated {now()}\n{summary}\n\nlog: {LOG}\nerror details: {ERRS}\n"
    try:
        tmp = STATUS + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, STATUS)
    except Exception as e:
        print(f"!!! could not write {STATUS}: {e}", file=sys.stderr, flush=True)


def banner(title, lines):
    bar = "#" * 78
    print("\n" + bar + "\n#" + " " * 76 + "#", flush=True)
    for t in [title] + list(lines):
        print("#  " + str(t)[:72].ljust(74) + "#", flush=True)
    print("#" + " " * 76 + "#\n" + bar + "\n", flush=True)


def popup(title, text):
    """Windows message box from a detached helper process: does not block, and stays up after we exit."""
    if os.name != "nt":
        return
    if os.environ.get("RUNFULL_NO_POPUP"):
        log(f"(message box suppressed by RUNFULL_NO_POPUP: {title})")
        return
    out = os.environ.get("RUNFULL_POPUP_FILE")
    if out:
        code = ("import sys; open(sys.argv[3],'w',encoding='utf-8').write(sys.argv[1]+'\\n'+sys.argv[2])")
        args = [sys.executable, "-c", code, title, text, out]
    else:
        code = ("import sys, ctypes; "
                "ctypes.windll.user32.MessageBoxW(0, sys.argv[2], sys.argv[1], 0x10 | 0x40000 | 0x10000)")
        args = [sys.executable, "-c", code, title, text]   # MB_ICONERROR | MB_TOPMOST | MB_SETFOREGROUND
    try:
        subprocess.Popen(args, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0), close_fds=True)
    except Exception as e:
        log(f"could not start the message box helper ({e}); showing it here")
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, text, title, 0x10 | 0x40000)
        except Exception as e2:
            log(f"message box failed too: {e2}")


# ------------------------------------------------------------------ worker side
def save_image_atomic(df, info, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"image_info"] = json.dumps({k: str(v) for k, v in info.items()}).encode()
    tmp = path + ".tmp"
    pq.write_table(table.replace_schema_metadata(meta), tmp)
    os.replace(tmp, path)


def _init(traffic_dir, what="traffic"):
    global et, WHAT
    WHAT, et = what, MODULES[what]
    et.TRAFFIC = traffic_dir                       # spawned workers re-import extract_traffic: set it again
    if hasattr(et, "configure"):                   # --what both: folders + frozen graph of the dataset root
        et.configure()
    et.save_image = save_image_atomic
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C is handled by the main process only
    except Exception:
        pass
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


def _safe_worker(path):
    if os.environ.get("RUNFULL_TEST_CRASH") and os.path.basename(path) == os.environ["RUNFULL_TEST_CRASH"]:
        os._exit(1)                                # test hook: simulate a hard worker death
    if os.environ.get("RUNFULL_TEST_HANG") and os.path.basename(path) == os.environ["RUNFULL_TEST_HANG"]:
        time.sleep(10 ** 6)                        # test hook: simulate a hung image
    try:
        out, info = et._worker(path)
        return path, info, None, None
    except Exception as e:
        return path, None, f"{type(e).__name__}: {e}".replace("\n", " ")[:300], traceback.format_exc()


# ------------------------------------------------------------------ main side
def prefix():
    return getattr(et, "COMBINED_PREFIX", "traffic")


def combine_day(day):
    files = sorted(glob.glob(os.path.join(et.TRAFFIC, day, "*.parquet")))
    if not files:
        return []
    out = os.path.join(et.TRAFFIC, f"{prefix()}_{day}.parquet")
    pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    if hasattr(et, "combine_extra"):               # --what both: runs_<day>.parquet
        et.combine_extra(day)
    return [json.loads(pq.read_schema(f).metadata[b"image_info"]) for f in files]


def readable(path):
    """True if the parquet file exists and its footer can be read (a write cut off by a kill fails this)."""
    try:
        pq.read_metadata(path)
        return True
    except Exception:
        return False


def write_timestamps(infos_by_day):
    infos = [i for d in sorted(infos_by_day) for i in infos_by_day[d]]
    if not infos:
        return 0
    ts = pd.DataFrame(infos)
    ts["timestamp"] = pd.to_datetime(ts.timestamp).dt.tz_convert(et.TZ)
    for c in ["failed_tile_frac", "seconds"]:
        ts[c] = ts[c].astype(float)
    ts["n_segments_observed"] = ts.n_segments_observed.astype(int)
    ts = ts.sort_values("timestamp").reset_index(drop=True)
    tmp = os.path.join(et.TRAFFIC, "timestamps.parquet.tmp")
    ts.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(et.TRAFFIC, "timestamps.parquet"))
    return len(ts)


def keep_awake(on):
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


class Fatal(Exception):
    pass


def startup_checks(a):
    if not os.path.isdir(a.archive):
        raise Fatal(f"archive folder not found: {a.archive}  (is the USB drive plugged in? is the path right?)")
    days = sorted(d for d in os.listdir(a.archive) if os.path.isdir(os.path.join(a.archive, d)))
    if not days:
        raise Fatal(f"archive folder {a.archive} has no day sub-folders")
    if a.days:
        missing = [d for d in a.days if d not in days]
        if missing:
            raise Fatal(f"--days not found in the archive: {' '.join(missing)}")
    for f in STATIC_FILES:
        p = os.path.join(et.GRAPH, f)
        if not os.path.exists(p):
            raise Fatal(f"static table missing: {p}  (extract_traffic.py needs it)")
    if not os.path.exists(os.path.join(et.GRAPH, "alignment.json")) and \
       not os.path.exists(os.path.join(et.ROOT, "prototype", "osm_check", "scores.json")):
        raise Fatal("image alignment missing: phase1/output/graph/alignment.json")
    os.makedirs(et.TRAFFIC, exist_ok=True)
    for d in check_disks():
        g = free_gb(d)
        if g < MIN_FREE_GB_START:
            raise Fatal(f"only {g:.2f} GB free on {d}; need at least {MIN_FREE_GB_START} GB. Free some disk space first.")
    return days, free_gb(et.TRAFFIC)


def check_disks():
    """Drives whose free space matters: the output folder, and the system drive (on this machine the Google
    Drive G: is cached on C:, and the page file and temp files live there too)."""
    out = [et.TRAFFIC]
    sysd = os.environ.get("SystemDrive")
    if sysd and os.path.splitdrive(os.path.abspath(et.TRAFFIC))[0].upper() != sysd.upper():
        out.append(sysd + os.sep)
    return out


def kill_pool(ex):
    """Terminate the worker processes (used for a timeout or Ctrl+C), then drop the executor."""
    if ex is None:
        return
    try:
        procs = list((getattr(ex, "_processes", None) or {}).values())
    except Exception:
        procs = []
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    for p in procs:
        try:
            p.join(10)
        except Exception:
            pass


def run(a):
    days, gb = startup_checks(a)
    if a.days:
        days = [d for d in days if d in a.days]
    paths = [p for d in days for p in sorted(glob.glob(os.path.join(a.archive, d, "*.png")))]
    if not paths:
        raise Fatal(f"no .png files found in the selected day folders of {a.archive}")
    for d in [et.TRAFFIC] + (et.extra_dirs() if hasattr(et, "extra_dirs") else []):
        for t in glob.glob(os.path.join(d, "*", "*.parquet.tmp")) + glob.glob(os.path.join(d, "*.parquet.tmp")):
            os.remove(t)                                            # left by an interrupted write
    done_fn = getattr(et, "is_done", lambda p: os.path.exists(et.out_path(p)))
    todo = [p for p in paths if not done_fn(p)]
    total = len(todo)
    left = defaultdict(int)
    for p in todo:
        left[os.path.basename(os.path.dirname(p))] += 1
    log(f"START {len(paths)} images in {len(days)} days; {len(paths) - total} already done, "
        f"{total} to do; workers={a.workers}; timeout={a.timeout} min; free disk: "
        + ", ".join(f"{d} {free_gb(d):.1f} GB" for d in check_disks()))
    write_status("RUNNING", f"starting: {total} images to do")

    # days already complete: make sure their combined file exists, collect their info for timestamps.parquet
    infos_by_day = {}
    for d in days:
        if left[d] == 0:
            extra = et.extra_day_files(d) if hasattr(et, "extra_day_files") else []
            if not all(readable(f) for f in [os.path.join(et.TRAFFIC, f"{prefix()}_{d}.parquet")] + extra):
                # missing, or cut off by a kill
                infos_by_day[d] = combine_day(d)
            else:
                infos_by_day[d] = [json.loads(pq.read_schema(f).metadata[b"image_info"])
                                   for f in sorted(glob.glob(os.path.join(et.TRAFFIC, d, "*.parquet")))]
    write_timestamps(infos_by_day)

    disks = check_disks()                # output drive + system drive (Google Drive cache, page file, temp)
    st = dict(done=0, errors=0, consec=0, t0=time.time(), last_done=time.time(), fatal=None)
    queue = deque(todo)
    strikes = defaultdict(int)           # how often an image was in flight when the pool broke
    inflight = {}                        # future -> (path, submit time)
    ex = None

    def status_line():
        el = time.time() - st["t0"]
        rate = el / st["done"] if st["done"] else 0
        eta = rate * (total - st["done"]) / 3600
        return (f"{st['done']}/{total} images done, {st['errors']} errors, "
                f"{rate:.1f} s/img, ETA {eta:.1f} h, elapsed {el / 3600:.1f} h")

    def finish(path, info=None, err=None, tb=None, kind="ERROR"):
        st["done"] += 1
        st["last_done"] = time.time()
        day = os.path.basename(os.path.dirname(path))
        left[day] -= 1
        if err:
            st["errors"] += 1
            st["consec"] += 1
            log(f"{kind} {os.path.basename(path)}: {err}  (details in run_errors.txt)")
            log_traceback(path, tb or err, kind)
            if not os.path.isdir(a.archive):
                st["fatal"] = st["fatal"] or f"archive drive not found: {a.archive} (unplugged?)"
            elif st["consec"] >= MAX_CONSECUTIVE_ERRORS:
                st["fatal"] = st["fatal"] or f"too many consecutive errors ({st['consec']} in a row)"
        else:
            st["consec"] = 0
            rate = (time.time() - st["t0"]) / st["done"]
            peak = info.get("peak_mem_gb") if info else None
            log(f"{st['done']}/{total} {os.path.basename(path)} {info['seconds'] if info else '-'} s "
                f"(peak {peak} GB) | {rate:.1f} s/img overall, ETA {rate * (total - st['done']) / 3600:.1f} h, "
                f"errors {st['errors']}")
        if left[day] == 0:
            infos_by_day[day] = combine_day(day)
            n = write_timestamps(infos_by_day)
            log(f"DAY {day} combined ({len(infos_by_day[day])} images); timestamps.parquet has {n}")
        for d in disks:                      # every image: a full disk makes every write fail
            try:
                g = free_gb(d)
            except Exception:
                continue
            if g < MIN_FREE_GB_RUN:
                st["fatal"] = st["fatal"] or (f"disk almost full: only {g:.2f} GB free on {d} "
                                              f"(free some space, then run the same command again)")
        if st["done"] % STATUS_EVERY == 0:
            write_status("RUNNING", status_line())

    def new_pool():
        kw = dict(max_workers=a.workers, initializer=_init, initargs=(et.TRAFFIC, WHAT))
        if sys.version_info >= (3, 11):
            kw["max_tasks_per_child"] = 300
        return ProcessPoolExecutor(**kw)

    keep_awake(True)
    try:
        ex = new_pool()
        while (queue and not st["fatal"]) or inflight:
            # submit; an image that was in flight during a pool break is retried ALONE, so blame is exact
            while queue and not st["fatal"] and len(inflight) < a.workers:
                nxt = queue[0]
                if strikes[nxt] and inflight:
                    break
                if inflight and any(strikes[p] for p, _ in inflight.values()):
                    break
                if not os.path.isdir(a.archive):
                    st["fatal"] = f"archive drive not found: {a.archive} (unplugged?)"
                    break
                queue.popleft()
                inflight[ex.submit(_safe_worker, nxt)] = (nxt, time.time())
            if not inflight:
                break

            done_f, _ = wait(list(inflight), timeout=5, return_when=FIRST_COMPLETED)
            broken = []
            for f in done_f:
                path, _t = inflight.pop(f)
                try:
                    p, info, err, tb = f.result()
                    finish(p, info, err, tb)
                except BrokenProcessPool:
                    broken.append(path)
                except Exception as e:                       # e.g. a result that could not be sent back
                    finish(path, err=f"{type(e).__name__}: {e}"[:300], tb=traceback.format_exc())

            if broken:
                # every in-flight future fails with the pool; collect the rest of them too
                for f in list(inflight):
                    path, _t = inflight.pop(f)
                    broken.append(path)
                log(f"!!! WORKER PROCESS DIED (BrokenProcessPool: out of memory, crash or killed). "
                    f"In flight: {', '.join(os.path.basename(p) for p in broken)}. Rebuilding the pool.")
                kill_pool(ex)
                retry = []
                for p in broken:
                    strikes[p] += 1
                    if strikes[p] >= 2:
                        finish(p, err="worker process died twice on this image (BrokenProcessPool)",
                               tb="the worker process running this image died hard (os exit / out of memory / "
                                  "segfault / killed) twice, the second time while it ran alone",
                               kind="ERROR")
                    else:
                        retry.append(p)
                queue.extendleft(reversed(retry))
                if retry:
                    log(f"will retry once, one at a time: {', '.join(os.path.basename(p) for p in retry)}")
                if st["fatal"]:
                    ex = None
                    break
                ex = new_pool()
                continue

            # per-image timeout
            late = [(f, p) for f, (p, t) in inflight.items() if time.time() - t > a.timeout * 60]
            if late:
                for f, p in late:
                    inflight.pop(f)
                    finish(p, err=f"took longer than {a.timeout} min, worker killed", kind="TIMEOUT",
                           tb=f"TIMEOUT: no result after {a.timeout} min; the worker process was terminated")
                others = [p for p, _ in inflight.values()]
                inflight.clear()
                log(f"!!! TIMEOUT: killing the worker pool and restarting it"
                    + (f"; re-queued {len(others)} other in-flight image(s)" if others else ""))
                kill_pool(ex)
                queue.extendleft(reversed(others))
                ex = new_pool()
                continue

            if time.time() - st["last_done"] > HEARTBEAT_S:
                log(f"HEARTBEAT nothing finished for {(time.time() - st['last_done']) / 60:.0f} min; "
                    f"{len(inflight)} image(s) in flight: "
                    f"{', '.join(os.path.basename(p) for p, _ in inflight.values())}")
                st["last_done"] = time.time()
    except BaseException:                    # Ctrl+C or a crash in the main process: stop the workers now
        kill_pool(ex)                        # (a killed worker leaves at most a .tmp file, deleted next start)
        ex = None
        raise
    finally:
        if ex is not None:
            ex.shutdown(wait=True)
        keep_awake(False)

    el = time.time() - st["t0"]
    if st["fatal"]:
        raise Fatal(f"{st['fatal']}. Stopped after {st['done']}/{total} images ({st['errors']} errors); "
                    f"{len(queue)} images not started. Fix the problem and run the same command again to resume.")
    log(f"END {st['done']} processed, {st['errors']} errors, {el:.0f} s")
    return st["done"], st["errors"], total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="folder with one sub-folder of PNGs per day")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--days", nargs="*", help="only these days (default: all)")
    ap.add_argument("--timeout", type=float, default=10, help="minutes per image before it is killed (default 10)")
    ap.add_argument("--what", choices=sorted(MODULES), default="traffic",
                    help="traffic = only the frac_* table, into phase1/output/traffic (default, as before); "
                         "both = shares + runs in one pass, into the dataset root given by --out "
                         "(default phase1/output2)")
    ap.add_argument("--out", default=None,
                    help="--what both: dataset root (default phase1/output2). --what traffic: testing only, "
                         "write all outputs to this folder")
    a = ap.parse_args()
    global et, WHAT
    WHAT, et = a.what, MODULES[a.what]
    if a.what == "both":
        root = os.path.abspath(a.out or et.DEFAULT_ROOT)
        if root == os.path.abspath(et.OLD_ROOT):
            sys.exit("--what both must not write into phase1/output (use phase1/output2)")
        set_out_dir(os.path.join(root, "traffic"))
        os.makedirs(et.TRAFFIC, exist_ok=True)
        try:
            et.configure()                         # checks <root>/graph; points the readers at it
        except Exception as e:
            log(f"FATAL {e}")
            write_status("FAILED", str(e))
            banner("RUN FAILED", [str(e)[i:i + 72] for i in range(0, min(len(str(e)), 288), 72)])
            sys.exit(1)
    else:
        set_out_dir(os.path.abspath(a.out) if a.out else et.TRAFFIC)
    os.makedirs(et.TRAFFIC, exist_ok=True)
    log(f"RUN python {platform.python_version()} ({sys.executable}); args: {' '.join(sys.argv[1:])}; "
        f"output: {et.TRAFFIC}; pid {os.getpid()}")
    try:
        done, errors, total = run(a)
    except KeyboardInterrupt:
        log("STOPPED by user (Ctrl+C). Nothing half-written is kept; run the same command again to resume.")
        write_status("STOPPED", "stopped by user (Ctrl+C); run the same command again to resume")
        banner("STOPPED by user", ["run the same command again to resume"])
        sys.exit(130)
    except BaseException as e:
        if isinstance(e, SystemExit):
            raise
        msg = str(e) if isinstance(e, Fatal) else f"{type(e).__name__}: {e}"
        log(f"FATAL {msg}")
        if not isinstance(e, Fatal):
            tb = traceback.format_exc()
            log("FATAL traceback:\n" + tb.rstrip())
            log_traceback("(main process)", tb, "FATAL")
        log("END FAILED (exit code 1)")
        write_status("FAILED", msg)
        banner("RUN FAILED", [msg[i:i + 72] for i in range(0, min(len(msg), 288), 72)] +
               ["", f"see {LOG}"])
        popup("Traffic extraction FAILED", f"{msg}\n\nSee {LOG}")
        sys.exit(1)

    if errors:
        summary = f"{done}/{total} images processed, {errors} FAILED (see run_errors.txt). " \
                  f"Run the same command again to retry them."
        write_status("FINISHED_WITH_ERRORS", summary)
        banner("FINISHED WITH ERRORS", [f"{errors} of {done} images failed", f"details: {ERRS}",
                                        "run the same command again to retry them"])
        popup("Traffic extraction finished WITH ERRORS", f"{summary}\n\nSee {ERRS}")
        sys.exit(2)
    write_status("FINISHED_OK", f"{done}/{total} images processed, 0 errors")
    banner("FINISHED OK", [f"{done} images processed, 0 errors"])


if __name__ == "__main__":
    main()
