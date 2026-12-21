"""03 - Extra runs on Colab (one GPU), script version of 03_colab_extra_runs.ipynb for headless runs.

    export KAGGLE_USERNAME=mtayyabtahir KAGGLE_KEY=...      # downloads the two private Kaggle datasets
    python 03_colab_extra_runs.py                           # WORK_DIR (default /content) holds data, code, results

Runs DCRNN without position features / weather and the little-data curve for GWN and DCRNN (one GPU queue).
Re-running skips finished runs and resumes unfinished ones. Output: $WORK_DIR/results/ and results_03_colab.zip.
"""
# ==== 1. Install pinned packages, print versions and the GPUs ====
import os, sys, subprocess, shutil, time
SMOKE = os.environ.get("SMOKE") == "1"          # SMOKE=1: local CPU test on synthetic data (no install, tiny runs)
T_START = time.time()
# = requirements-train.txt, verified on Kaggle (torch 2.11 is preinstalled there: never reinstall it)
PINNED = ["chronos-forecasting==3.0.0", "transformers==5.20.2", "torch_geometric==2.8.1", "numpy==2.1.3",
          "pandas==2.3.3", "scipy==1.16.3", "huggingface_hub==1.33.0", "accelerate==1.15.0"]
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINNED], check=True)
import numpy, torch, transformers, chronos, torch_geometric
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| chronos", getattr(chronos, "__version__", "3.0.0"),
      "| torch_geometric", torch_geometric.__version__)
print("CUDA:", torch.cuda.is_available(), "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)

# ==== 2. Settings (edit batch sizes after the GPU benchmark) ====
BS_GWN = 8                   # keep the same values as notebook 02 so the runs are comparable
BS_DCRNN = 8                 # DCRNN: 14.4 min/epoch and 12.2 GB on a T4 (measured)
NUM_WORKERS = 2
DEADLINE_H = 20.0            # no run starts unless it can finish before this; running jobs stop at HARD_STOP_H
HARD_STOP_H = 22.0
WORK = os.environ.get("WORK_DIR", "/content" if os.path.isdir("/content") else os.path.abspath("work"))
USE_DRIVE = os.environ.get("USE_DRIVE") == "1"
PROJECT = "/content/drive/MyDrive/MS AI/Semester_3/DLforTimeSpaceGraph/project/project"   # only with USE_DRIVE=1

# One entry per run: (run name = results folder, expected minutes on a T4, flags)
# Training stops at --time_budget_min (80 full data, 30 little-data) or early stopping.
RUNS = [
    ("dcrnn_nopos_s0",           95, "--model dcrnn --no_pos_feats"),
    ("dcrnn_nowx_s0",            95, "--model dcrnn --no_weather"),
    ("gwn_both_tf0.05_s0",       35, "--model gwn --adj both --train_frac 0.05"),
    ("gwn_both_tf0.1_s0",        35, "--model gwn --adj both --train_frac 0.1"),
    ("gwn_both_tf0.25_s0",       35, "--model gwn --adj both --train_frac 0.25"),
    ("gwn_none_tf0.05_s0",       20, "--model gwn --adj none --train_frac 0.05"),
    ("gwn_none_tf0.1_s0",        30, "--model gwn --adj none --train_frac 0.1"),
    ("gwn_none_tf0.25_s0",       35, "--model gwn --adj none --train_frac 0.25"),
    ("dcrnn_tf0.05_s0",          35, "--model dcrnn --train_frac 0.05"),
    ("dcrnn_tf0.1_s0",           35, "--model dcrnn --train_frac 0.1"),
    ("dcrnn_tf0.25_s0",          35, "--model dcrnn --train_frac 0.25"),
]

# ==== 3. Paths: code + data downloaded from the two private Kaggle datasets to the local disk ====
import glob, json
if SMOKE:
    LOCAL = os.environ["SMOKE_DIR"]
    CODE_SRC = os.path.abspath(os.environ.get("CODE_DIR", "../phase1"))
    DRIVE_RES = os.path.join(LOCAL, "drive_results")             # stands in for Drive
else:
    LOCAL = WORK
    os.makedirs(LOCAL, exist_ok=True)
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        try:                                                     # browser Colab: secrets panel
            from google.colab import userdata
            os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
            os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
        except Exception as e:
            raise SystemExit(f"set KAGGLE_USERNAME and KAGGLE_KEY ({e})")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
    for ds, sub in [("mtayyabtahir/lahore-traffic-code", "kaggle_code"),
                    ("mtayyabtahir/lahore-traffic-model-input", "kaggle_model_input")]:
        dst = os.path.join(LOCAL, sub)
        if not os.path.isdir(dst):
            subprocess.run(["kaggle", "datasets", "download", "-d", ds, "-p", dst, "--unzip"], check=True)
    hits = sorted(glob.glob(os.path.join(LOCAL, "kaggle_code", "**", "models", "train.py"), recursive=True))
    CODE_SRC = os.path.dirname(os.path.dirname(hits[0]))
    DRIVE_RES = None
    if USE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        if os.path.isdir(PROJECT):
            DRIVE_RES = os.path.join(PROJECT, "phase1", "results")
        else:
            print("WARNING: project folder not on this Drive; results stay local:", PROJECT)
RES = os.path.join(LOCAL, "results")
CODE = os.path.join(LOCAL, "code")
shutil.copytree(CODE_SRC, CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "output*", "results"))
sys.path.insert(0, CODE)
import run_queue as rq
DATA = os.path.join(LOCAL, "model_input")
if SMOKE:
    from models.make_synthetic import make
    if not os.path.exists(os.path.join(DATA, "X.npy")):
        make(DATA, N=40, T=300, seed=3)
else:
    rq.prepare_data(rq.find_dir([os.path.join(LOCAL, "kaggle_model_input", "**", "X_index.json"),
                                 os.path.join(LOCAL, "kaggle_model_input", "**", "X.npy")], "model_input"), DATA)
os.makedirs(RES, exist_ok=True)
if DRIVE_RES:                           # resume: bring back this notebook's runs from Drive (finished or partial)
    for name, _, _ in RUNS:
        rq.copy_runs(os.path.join(DRIVE_RES, name), os.path.join(RES, name))
print("CODE", CODE, "| DATA", DATA, "| RES", RES, "| Drive copy:", DRIVE_RES)

# ==== 4. Train: one queue on the single GPU (finished runs are copied to Drive at once if USE_DRIVE=1) ====
SM_NEURAL = ["--max_epochs", 1, "--batch_size", 4, "--hidden", 8, "--skip", 16, "--end", 16, "--rnn_hidden", 8,
             "--num_workers", 0, "--time_budget_min", 5]
BS = {"gwn": BS_GWN, "dcrnn": BS_DCRNN}

def command(name, flags):
    f = flags.split()
    cmd = [sys.executable, "-m", "models.train", "--data_dir", DATA, "--results_dir", RES, "--run_name", name, *f,
           "--in_memory", "--num_workers", NUM_WORKERS, "--max_epochs", 40, "--patience", 6,
           "--batch_size", BS[f[1]], "--time_budget_min", 30 if "--train_frac" in f else 80]
    return cmd + (SM_NEURAL if SMOKE else [])

def to_drive(run):
    if DRIVE_RES:
        rq.copy_runs(os.path.join(RES, run["name"]), os.path.join(DRIVE_RES, run["name"]), max_mb=200)

jobs = [dict(name=n, gpu=0, minutes=m, cmd=command(n, f)) for n, m, f in RUNS]
status = rq.run_queues(jobs, RES, CODE, deadline=T_START + 3600 * DEADLINE_H,
                       hard_deadline=T_START + 3600 * HARD_STOP_H, poll_s=10 if SMOKE else 300, on_finish=to_drive)

# ==== 5. Extra table at red_share >= 0.5, aggregate tables, zip (and copy to Drive if USE_DRIVE=1) ====
rq.finish(RES, DATA, CODE)
OUT_ZIP = os.path.join(LOCAL, "results_03_colab.zip")
rq.pack_results(RES, OUT_ZIP)
if DRIVE_RES:
    for name, _, _ in RUNS:
        rq.copy_runs(os.path.join(RES, name), os.path.join(DRIVE_RES, name), max_mb=200)
    rq.copy_runs(os.path.join(RES, "tables"), os.path.join(DRIVE_RES, "tables_03_colab"), max_mb=200)
import pandas as pd
if os.path.exists(os.path.join(RES, "tables", "main.csv")):
    print(pd.read_csv(os.path.join(RES, "tables", "main.csv")).round(4).to_string())
print(f"total {(time.time() - T_START) / 3600:.2f} h")
