# FM + adapter: exact run recipe (Kaggle T4 x2, or Colab)

Frozen Chronos-Bolt-small ("TIME") + GATv2 adapter over the road graph ("SPACE"). All commands are run from
`phase1/` (the folder that contains `models/`). Every run writes `results/<run_name>/{test_preds.npz,
metrics.json, log.txt, args.json, history.json, ckpt_last.pt, ckpt_best.pt}` and appends one row to
`results/summary.csv`, scored by `models.evaluate.evaluate_run`, the same scorer as Graph WaveNet and the baselines.
The test anchors are identical to `models.train` (P = 12, horizons 1/2/4), so the numbers are directly comparable.

## 0. Inputs and setup

**Needed besides `phase1/output2/model_input/`:**
- code: `phase1/models/` (incl. `models/fm_adapter/`)
- E8b only: `phase1/output2/external/pm25_zones/zone_hourly.parquet` (+ `model_input/split.json`)
- internet (Kaggle: Settings, Internet on) for the first download of `amazon/chronos-bolt-small` (~190 MB) and
  `amazon/chronos-2` (~480 MB) into the HF cache

`model_input/` ships X as `X_part_*.npy` + `X_index.json`. `models.data.load_X` reads the parts directly. For speed,
copy `model_input/` to the local disk and build one local `X.npy` once:

```bash
pip -q install chronos-forecasting torch_geometric statsmodels   # torch is preinstalled on Kaggle/Colab
DATA=/kaggle/tmp/model_input            # Colab: /content/model_input   (LOCAL disk, never Drive)
CACHE=/kaggle/tmp/fm_cache              # Colab: /content/fm_cache      (~10 GB, LOCAL disk only)
RES=/kaggle/working/results             # Colab: <Drive project>/phase1/results  (small files only)
cp -r <input>/model_input $DATA
python -c "from models.data import assemble_X; assemble_X('$DATA', '$DATA/X.npy')" && rm $DATA/X_part_*.npy
```

Never put the cache or any file over 200 MB on Google Drive. The results files are small: `test_preds.npz` is about
50–100 MB compressed and the checkpoints are about 4 MB.

## 1. Build the Chronos-Bolt cache (once per session, both GPUs)

By default the cache holds only the steps that are used: every 2nd train anchor, all val and all test anchors,
about 6,000 of the 9,429 steps.

```bash
F="--data_dir $DATA --cache_dir $CACHE --fm amazon/chronos-bolt-small --dtype fp16"
python -m models.fm_adapter.fm_cache $F --stage prepare                       # ~3 min: steps, PCA (train only), allocate
CUDA_VISIBLE_DEVICES=0 python -m models.fm_adapter.fm_cache $F --stage run --shard 0/2 > cache0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -m models.fm_adapter.fm_cache $F --stage run --shard 1/2 > cache1.log 2>&1 &
wait
python -m models.fm_adapter.fm_cache $F --stage merge --shard 0/2              # checks both shards, marks complete
C=$CACHE/chronos-bolt-small_L96_k64
```

**Cost**

| | Value |
|---|---|
| Disk | ~10 GB (365 B per node-step: 128-d PCA representation + 2×27 quantiles + obs count) |
| Steps × series | ~6,000 steps × 9,154 series (cong + red per node) ≈ 55 M series of length 96 |
| GPU memory | ~3–5 GB per shard at `--anchors_per_batch 4` (raise to 8 if memory allows) |
| T4 time, fp32 | ~1.5 h on 1 GPU, **~45 min with 2 shards** |
| T4 time, fp16 | about 2–3× faster (~20–30 min with 2 shards) |

These times are estimates: about 0.3 GFLOP per series for bolt-small, i.e. about 1.7×10¹⁶ FLOP. Check the
`series/s` and `ETA` lines in `cache*.log` after about 2 minutes. For all 9,429 steps (`--train_every 1`) the cost is
about 1.6× higher (~15 GB).

The cache stage is resumable: re-run the same `run` command and it continues from `progress_shard<i>of2.json`.
fp16 batches whose output is not finite are recomputed in fp32; the count is logged as `fp16 fallbacks`. A Kaggle
session restart wipes `/kaggle/tmp`, so the cache must be rebuilt in each new session.

## 2. E2: zero-shot foundation models (no training)

```bash
python -m models.fm_adapter.zeroshot bolt --data_dir $DATA --cache $C --results_dir $RES                     # -> zs_chronos-bolt-small
python -m models.fm_adapter.zeroshot chronos2 --data_dir $DATA --results_dir $RES --c2_mode group --group 64 \
       --val_every 4 --test_every 4 --batch_size 1024                                                          # -> zs_chronos2_group_g64
# optional, the "no cross-series attention" contrast:
python -m models.fm_adapter.zeroshot chronos2 --data_dir $DATA --results_dir $RES --c2_mode univariate \
       --val_every 4 --test_every 4 --batch_size 1024                                                          # -> zs_chronos2_univariate
```

**Cost**

| Run | T4 time | GPU memory |
|---|---|---|
| Bolt zero-shot | ~2 min (reads the cache) | none (CPU) |
| Chronos-2 (each) | ~20–40 min | ~3 GB |

Chronos-2 is scored on every 4th val/test anchor. If time allows, `--test_every 2` gives a closer match to the full
test set.

## 3. E3 / E4: adapters (frozen FM + MLP or GAT)

Common flags: `T="--data_dir $DATA --cache $C --results_dir $RES --num_workers 4"`.
Two queues, one per GPU (`CUDA_VISIBLE_DEVICES=0` / `=1`), each a plain sequence of commands. Each run:

| | Value |
|---|---|
| T4 time | ~15–40 min (early stopping, `--time_budget_min 90` cap; about 1–2 min per epoch at batch 8) |
| GPU memory | ~2–4 GB |
| Disk | < 150 MB |

| run_name (folder in `$RES`) | command | question |
|---|---|---|
| `fm_mlp_map_s0` | `python -m models.fm_adapter.train_adapter $T --adapter mlp` | E3: FM + adapter, no graph (same parameter budget) |
| `fm_gat_map_s0` | `... --adapter gat --graph map` | E4: road graph (downstream + upstream relations) |
| `fm_gat_learned_s0` | `... --adapter gat --graph learned` | E4: learned kNN graph only |
| `fm_gat_both_s0` | `... --adapter gat --graph both` | E4: road + learned |
| `fm_gat_map_nopos_s0` | `... --graph map --no_pos_feats` | do positions along the road (features 7–11) matter? |
| `fm_gat_map_norep_s0` | `... --graph map --no_rep` | does the FM embedding add beyond its quantiles? |
| `fm_gat_map_nowx_s0` | `... --graph map --no_weather` | does weather matter? |
| `fm_gat_map_tf0.05_s0`, `_tf0.1_`, `_tf0.25_` | `... --graph map --train_frac 0.05` (0.1, 0.25) | little-data curve (the FM prior should help most here) |
| `fm_mlp_map_tf0.05_s0`, `_tf0.1_`, `_tf0.25_` | `... --adapter mlp --train_frac 0.05` (…) | same, without the graph |
| `fm_gat_map_s1`, `fm_mlp_map_s1` | add `--seed 1` | seed variance (if time allows) |

Suggested split:
- **GPU 0:** mlp_map, gat_map, gat_learned, gat_both, gat_map_nowx.
- **GPU 1:** gat_map_nopos, gat_map_norep, then the six train_frac runs (these are short: 5–25 % of the data).

Chronos-2 zero-shot goes at the end of the shorter queue.

A run that is interrupted resumes from `ckpt_last.pt` when the same command is run again. A finished run (`metrics.json`
+ `test_preds.npz` present) is skipped unless `--force` is given.

Trainable parameters (printed in `log.txt`, Chronos excluded) are about 0.25 M for map/mlp and 0.35 M for both.

## 4. E8b: PM2.5 and traffic (CPU, any machine)

```bash
python -m models.fm_adapter.pm25_fm --stride 3      # ~25 min CPU; writes results/E8b_pm25/*.csv (KB-sized)
```

## 5. After the runs

```bash
python -m models.evaluate $RES/<run> --thresh 0.5    # re-score any run at another congestion threshold (uses pred_red)
```

Copy `$RES/<run>/` folders (without `ckpt_*.pt` if space is tight) into `phase1/results/`; B's `models.aggregate` /
`collect_results` builds the final tables.
