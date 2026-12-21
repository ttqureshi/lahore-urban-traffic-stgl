# Run recipe: every run we need

All commands are run **from the `phase1/` folder** (the folder that contains `models/`).
`$DATA` is a **local** copy of `model_input/` (e.g. `/content/model_input` on Colab, `/tmp/model_input` on Kaggle) that
contains one assembled `X.npy` (see `models.data.assemble_X`; the chunked `X_part_*.npy` also work, just slower).
`$RES` is the results folder (e.g. `.../phase1/results` on Drive, or `/kaggle/working/results`).

Every run writes `$RES/<run_name>/` with: `test_preds.npz` (~50 MB, float16), `metrics.json`, `log.txt`,
`args.json`, `norm.json`, `ckpt_last.pt` / `ckpt_best.pt` (a few MB), and appends a row to `$RES/summary.csv`.
**Re-running the same command resumes** from the last finished epoch; a run with a `metrics.json` is skipped
(use `--force` to redo). Nothing written is larger than ~60 MB.

## 0. GPU check first (3 min, do this once per new machine)

```bash
python -m models.train --model gwn --adj both --data_dir $DATA --results_dir /tmp/smoke --run_name gpu_smoke \
  --batch_size 8 --in_memory --max_epochs 1 --max_train_batches 30 --max_eval_anchors 50
```
In `log.txt`, the line `ep0 it0 ... (Xs)` and the epoch time tell you seconds/iteration. One full epoch is
~800 iterations at batch 8 (6,408 training windows). If you get *CUDA out of memory*, use `--batch_size 4`.

## Common flags (copy into every neural run)

```bash
COMMON="--data_dir $DATA --results_dir $RES --in_memory --num_workers 2 --max_epochs 40 --patience 6"
```
Defaults that matter: threshold `--thresh 0.2`, P=12 input steps, horizons 1/2/4 steps, `--pos_weight 5`,
seed 0 (add `--seed 1`, `--seed 2` for extra seeds; the run name gets `_s1`, `_s2`), AMP on GPU,
early stopping on val loss, `--time_budget_min` caps training time (summed over resumes).

## The runs

Times are **estimates for one T4 16 GB** (not yet measured on a GPU; check step 0). "Budget" is the
`--time_budget_min` value: training stops at the budget or at early stopping, whichever is first; add
~5 min for prediction + evaluation.

| # | run (output folder `$RES/<name>`) | command | batch on T4 | expected time |
|---|---|---|---|---|
| 1 | `persistence` | `python -m models.train --model persistence --data_dir $DATA --results_dir $RES --num_workers 0` | - (CPU ok) | ~3-5 min |
| 2 | `hist_avg` | `python -m models.train --model hist_avg --data_dir $DATA --results_dir $RES --num_workers 0` | - (CPU ok) | ~3-5 min |
| 3 | `gwn_none_s0` | `python -m models.train --model gwn --adj none $COMMON --batch_size 8 --time_budget_min 80` | 8 (16 fits) | 40-70 min |
| 4 | `gwn_map_s0` | `python -m models.train --model gwn --adj map $COMMON --batch_size 8 --time_budget_min 80` | 8 | 60-85 min |
| 5 | `gwn_adaptive_s0` | `python -m models.train --model gwn --adj adaptive $COMMON --batch_size 8 --time_budget_min 80` | 8 | 60-85 min |
| 6 | `gwn_both_s0` | `python -m models.train --model gwn --adj both $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 7 | `dcrnn_s0` | `python -m models.train --model dcrnn $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 8 | `stgcn_s0` | `python -m models.train --model stgcn $COMMON --batch_size 16 --time_budget_min 60` | 16 | 30-60 min |
| 9 | `gwn_both_nopos_s0` | `python -m models.train --model gwn --adj both --no_pos_feats $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 10 | `dcrnn_nopos_s0` | `python -m models.train --model dcrnn --no_pos_feats $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 11 | `gwn_both_nowx_s0` | `python -m models.train --model gwn --adj both --no_weather $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 12 | `dcrnn_nowx_s0` | `python -m models.train --model dcrnn --no_weather $COMMON --batch_size 8 --time_budget_min 80` | 8 | 70-85 min |
| 13-15 | `hist_avg_tf0.05`, `_tf0.1`, `_tf0.25` | `python -m models.train --model hist_avg --train_frac F --data_dir $DATA --results_dir $RES --num_workers 0` | - | ~3 min each |
| 16-18 | `gwn_both_tf0.05_s0`, `_tf0.1_s0`, `_tf0.25_s0` | `python -m models.train --model gwn --adj both --train_frac F $COMMON --batch_size 8 --time_budget_min 30` | 8 | 15-35 min each |
| 19-21 | `gwn_none_tf0.05_s0`, `_tf0.1_s0`, `_tf0.25_s0` | `python -m models.train --model gwn --adj none --train_frac F $COMMON --batch_size 8 --time_budget_min 30` | 8 | 10-30 min each |
| 22-24 | `dcrnn_tf0.05_s0`, `_tf0.1_s0`, `_tf0.25_s0` | `python -m models.train --model dcrnn --train_frac F $COMMON --batch_size 8 --time_budget_min 30` | 8 | 15-35 min each |

`F` is 0.05, 0.1 or 0.25 (a chronological prefix of the training days; normalisation statistics and the
historical average are also computed from that prefix only). The 100 % points of the curve are runs 2, 3, 6, 7.

**Total GPU time** (runs 3-12 + 16-24): about 13-16 GPU-hours. Suggested split over 3 parallel GPUs:
- GPU 1: runs 6, 3, 9, 11, then 16-18 (~7 h)
- GPU 2: runs 4, 5, 7, 10, 12 (~7 h)
- GPU 3: runs 19-24, 8 (~4-5 h)
- CPU / any machine: runs 1, 2, 13-15.

On A100/L4 you can raise `--batch_size` to 16-32 (faster epochs; results stay comparable because early
stopping uses val loss), but keep one batch size per comparison group (all GWN ablations the same).

## After all runs

Copy every run folder into one `$RES`, then:
```bash
for d in $RES/*/test_preds.npz; do python -m models.evaluate $(dirname $d) --data_dir $DATA --thresh 0.5; done  # extra table at 0.5
python -m models.aggregate --results_dir $RES --data_dir $DATA --segments output2/graph/segments.parquet
```
Tables (CSV + LaTeX) go to `$RES/tables/`, figures to `$RES/figures/`.

## What each model sees (inputs per road segment and step)

12 traffic features (standardised on train, NaN -> 0) + 12 "is finite" flags + the mask + 4 time features
+ 6 weather variables of the segment's weather cell (`weather.npy` via `seg_to_cell.npy`, standardised on
train; **removed by `--no_weather`**) + log gap since the previous screenshot + 12 static features, plus the
last observed cong_score / red_share in the window. `--no_pos_feats` removes features 7-11 (and their flags).
Losses and metrics use only target cells with mask True; targets are never filled.
