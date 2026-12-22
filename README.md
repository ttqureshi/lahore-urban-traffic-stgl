# Lahore Urban Traffic: Spatiotemporal Graph Learning

AI651 course project. **Team:** Muhammad Tayyab Tahir Qureshi (25280024), Rifa Salman (25280059), Muhammad Ahmad (25280065).

We turn four months of Google Maps traffic screenshots of Lahore into a road-segment graph dataset and forecast
congestion on every road segment 1, 2 and 4 steps ahead (one step is about 16 minutes). Our main method is a
**frozen time-series foundation model (Chronos-Bolt) with a small graph adapter (GATv2) over the road graph**.
We compare it with Graph WaveNet, DCRNN, STGCN, Chronos zero-shot and simple baselines.

- **Data:** Google Maps screenshots with the traffic layer, 2025-06-11 to 2025-10-14 (113 days, 9,476 screenshots),
  provided by our course TA, Aleem Shakeel. Weather: Open-Meteo. PM2.5: OpenAQ.
- **Graph:** 4,577 directed road segments (nodes) from OpenStreetMap main roads, 8,031 "can drive into" edges.
- **Model input:** `X` = 9,429 time steps x 4,577 segments x 12 traffic features, plus mask, weather, static
  features and a chronological train / val / test split.

## Repository layout

```
README.md                 this file
requirements.txt          data-pipeline packages
requirements-train.txt    training packages (pinned)
docs/                     DATASET_GUIDE.md (20-minute guide), DATASET_REFERENCE.md (every table and file)
phase1/                   all code
  build_all.py              screenshots -> phase1/output2/ (graph, traffic, runs, clean index, weather, PM2.5)
  build_model_input.py      phase1/output2 -> phase1/output2/model_input/ (X, mask, split, ...)
  models/                   Graph WaveNet, DCRNN, STGCN, baselines, train / evaluate / aggregate, tests
  models/fm_adapter/        Chronos cache, GAT / MLP adapter, zero-shot, PM2.5 experiment (E8b), tests
  run_queue.py              runs the training queues of the notebooks (parallel GPUs, skip / resume, time guard)
  results/                  small results (metrics, tables, figures); big prediction files stay out of git
notebooks/                00 build model input (Colab), 01, 02, 04 training on Kaggle (2 GPUs), 03 extra runs (Colab)
  kaggle/                   kernel-metadata.json for `kaggle kernels push`
prototype/                our first prototype (OSM graph download, colour rules, map matching)
reports/                  mid_progress/ (submitted report + LaTeX), final/ (final report)
sample_dataset/           where the 6 reference screenshots go (not in git, see its README)
```

## Results

Test set (2025-09-23 to 10-14), 16 and 64 minutes ahead. From `phase1/results/tables/main_compact.csv`;
the full analysis is in the final report, [reports/final/main.pdf](reports/final/main.pdf), and the numbers digest in
[phase1/results/RESULTS_FOR_REPORT.md](phase1/results/RESULTS_FOR_REPORT.md).

| Model | MAE (16 min) | AUPRC congested (16 min) | MAE (64 min) | AUPRC congested (64 min) |
|---|---|---|---|---|
| Persistence | 0.0114 | 0.617 | 0.0157 | 0.466 |
| Historical average | 0.0180 | 0.564 | 0.0180 | 0.564 |
| Graph WaveNet (road graph) | 0.0108 | 0.788 | 0.0140 | 0.694 |
| Graph WaveNet (road + adaptive) | 0.0109 | 0.786 | 0.0142 | 0.686 |
| DCRNN | 0.0113 | 0.786 | 0.0146 | 0.698 |
| STGCN | 0.0110 | 0.789 | 0.0145 | 0.697 |
| Chronos-Bolt zero-shot | 0.0113 | 0.693 | 0.0147 | 0.570 |
| Chronos-2 zero-shot, grouped (every 4th anchor) | 0.0109 | 0.727 | 0.0142 | 0.606 |
| Chronos-Bolt + MLP adapter (no graph, 2 seeds) | 0.0112 | 0.795 | 0.0132 | 0.722 |
| **Chronos-Bolt + GAT adapter, road graph (ours, 2 seeds)** | 0.0110 | **0.798** | 0.0138 | **0.726** |

In short: the frozen Chronos-Bolt with a small adapter is best on AUPRC; the road graph adds only +0.003 to +0.004
AUPRC over the matched no-graph adapter, and with less training data the no-graph adapter is better. Jams that start
(emergence) remain hard to predict, and a time-of-day average is best at predicting jams that clear.

## How to reproduce

The data is too large for git (screenshots ~1 GB per day, `phase1/output2/` many GB). The steps:

**1. Dataset** (CPU, hours; only if you have the screenshots):
```bash
pip install -r requirements.txt
python phase1/build_all.py <folder with the day folders of PNG screenshots> --workers 2
```
This writes `phase1/output2/`. Everything about it is in [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md).

**2. Model input X:** `python phase1/build_model_input.py` (or run `notebooks/00_build_model_input_colab.ipynb`
in Colab, which also uploads `model_input/` as the private Kaggle dataset `mtayyabtahir/lahore-traffic-model-input`).

**3. Training** (GPU). The code is uploaded as the Kaggle dataset `mtayyabtahir/lahore-traffic-code` (= `phase1/`).
Three notebooks run in parallel:

| Notebook | Where | Runs | Time |
|---|---|---|---|
| `01_kaggle_fm_adapter.ipynb` | Kaggle, T4 x2 | Chronos-Bolt cache; GAT / MLP adapters, graph and input ablations, little-data curve, Bolt and Chronos-2 zero-shot | ~5-6 h |
| `02_kaggle_graph_models.ipynb` | Kaggle, T4 x2 | Graph WaveNet (4 adjacency settings), DCRNN, STGCN, input ablations, baselines | ~6 h |
| `03_colab_extra_runs.ipynb` | Colab, 1 GPU (browser or CLI) | DCRNN input ablations, little-data curve for DCRNN | ~3 h |
| `04_kaggle_gwn_little_data.ipynb` | Kaggle, T4 x2 | little-data curve for Graph WaveNet (road + adaptive, no graph) | ~1.5 h |

The two Kaggle notebooks run at the same time (two sessions, four T4s). `03_colab_extra_runs.py` is the same
notebook as a plain script for headless runs; it reads `KAGGLE_USERNAME` / `KAGGLE_KEY` from the environment.

```bash
kaggle kernels push -p notebooks/kaggle/01_fm_adapter
kaggle kernels push -p notebooks/kaggle/02_graph_models
```
Each run writes `results/<run>/` (`metrics.json`, `test_preds.npz`, logs). Re-running a notebook skips finished
runs and resumes unfinished ones from their checkpoint. The exact commands and expected times are in
[phase1/models/RUN_RECIPE_gwn.md](phase1/models/RUN_RECIPE_gwn.md) and
[phase1/models/fm_adapter/RUN_RECIPE_fm.md](phase1/models/fm_adapter/RUN_RECIPE_fm.md).

**4. Tables and figures:** put all `results/<run>/` folders from the three notebooks into `phase1/results/`, then
```bash
cd phase1
python -m models.aggregate --results_dir results --data_dir output2/model_input --segments output2/graph/segments.parquet
```
Tables (CSV + LaTeX) go to `phase1/results/tables/`, figures to `phase1/results/figures/`.

**Tests** (CPU, synthetic data, a few minutes):
```bash
cd phase1
python -m pytest models/tests -q
FM_SMOKE=1 python -m pytest models/fm_adapter/tests -q     # also runs chronos-bolt-tiny end to end
```

## Evaluation rules (short)

- Chronological split by day; normalisation statistics come from the training days only.
- Losses and metrics use only target cells that were actually observed (mask True); targets are never filled.
- A window never crosses a gap in the screenshot series. All models are scored on the same test anchors by
  the same scorer (`phase1/models/evaluate.py`).
- "Congested" means red share >= 0.2 (main) and >= 0.5 (extra table).
