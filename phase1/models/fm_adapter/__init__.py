"""Frozen time-series foundation model (Chronos-Bolt) + GAT adapter.

Question studied: "Do time-series foundation models need a graph?"

Modules
-------
common         shared helpers: data loading (reuses models.data), context windows, node subsets
fm_cache       run frozen Chronos-Bolt once per (anchor step, node); cache pooled encoder
               representations + quantile forecasts to disk (float16 memmaps)
model          NOW encoder, fusion, relational GATv2 adapter (downstream/upstream/learned),
               MLP adapter (same budget, no message passing), residual + state-conditional heads
train_adapter  train / evaluate one adapter variant; writes the shared prediction format
zeroshot       Chronos-Bolt zero-shot (from the cache) and Chronos-2 zero-shot (grouped, cross-series)
pm25_fm        E8b: Chronos-2 PM2.5 forecasting with / without traffic covariates + panel regression

All outputs use the shared format of models.evaluate (save_preds / evaluate_run):
results/<run>/{test_preds.npz, metrics.json} and a row appended to results/summary.csv.
Exact commands: RUN_RECIPE_fm.md.
"""
