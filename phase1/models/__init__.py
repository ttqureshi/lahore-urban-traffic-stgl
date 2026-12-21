"""Spatio-temporal forecasting of Lahore traffic congestion.

Modules
-------
data       loading `model_input/` (memory-mapped), window construction, normalisation
gwn        Graph WaveNet (Wu et al., IJCAI 2019), adjacency ablation {none,map,adaptive,both}
baselines  persistence and historical average
metrics    masked regression / classification / transition metrics
train      single CLI: python -m models.train --model {persistence,hist_avg,gwn,stgcn}
evaluate   re-score saved test predictions (e.g. at another congestion threshold)
collect_results  merge results/*/metrics.json into results/summary_all.csv
make_synthetic   small fake model_input/ for tests
"""
