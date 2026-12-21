"""CPU smoke tests: every model trains 2 epochs on tiny synthetic data, writes the
shared test_preds.npz + metrics.json, resumes, re-scores, aggregates."""
import json
import os

import numpy as np
import pytest

from models import train, evaluate, aggregate
from models.make_synthetic import make


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make(str(tmp_path_factory.mktemp("syn")), N=40, T=260, seed=2)


COMMON = ["--num_workers", "0", "--batch_size", "4", "--hidden", "8", "--skip", "16", "--end", "16", "--rnn_hidden", "8"]


def _check_run(run, N=40):
    m = json.load(open(os.path.join(run, "metrics.json")))
    o = m["test"]["h1"]["overall"]
    assert np.isfinite(o["mae"]) and 0 <= o["mae"] < 1
    z = np.load(os.path.join(run, "test_preds.npz"))
    K = len(z["t_index"])
    for k in ("pred_score", "prob_cong"):
        assert z[k].dtype == np.float16 and z[k].shape == (K, N, 3)
    assert list(z["horizons"]) == [1, 2, 4] and json.loads(str(z["meta_json"]))["run_name"]
    return m


@pytest.mark.parametrize("model,adj", [("persistence", "both"), ("hist_avg", "both"), ("gwn", "none"),
                                       ("gwn", "map"), ("gwn", "adaptive"), ("gwn", "both"), ("dcrnn", "both"),
                                       ("stgcn", "both")])
def test_model_runs(syn, tmp_path, model, adj):
    res = str(tmp_path / "res")
    train.main(["--model", model, "--adj", adj, "--data_dir", syn, "--results_dir", res, "--max_epochs", "2"] + COMMON)
    run = [os.path.join(res, r) for r in os.listdir(res) if os.path.isdir(os.path.join(res, r))][0]
    m = _check_run(run)
    assert os.path.exists(os.path.join(res, "summary.csv"))
    if model in ("gwn", "stgcn", "dcrnn"):
        assert m["epochs"] == 2


def test_resume_rethreshold_aggregate(syn, tmp_path):
    res = str(tmp_path / "res")
    args = ["--model", "gwn", "--adj", "both", "--data_dir", syn, "--results_dir", res] + COMMON
    train.main(args + ["--max_epochs", "1"])
    run = os.path.join(res, "gwn_both_s0")
    os.remove(os.path.join(run, "metrics.json"))           # simulate: killed after epoch 1
    train.main(args + ["--max_epochs", "2"])
    assert "RESUMED from epoch 1" in open(os.path.join(run, "log.txt")).read()
    assert json.load(open(os.path.join(run, "metrics.json")))["epochs"] == 2
    evaluate.main([run, "--data_dir", syn, "--thresh", "0.5"])
    m5 = json.load(open(os.path.join(run, "metrics_t0.5.json")))
    assert m5["score_used"] == "pred_red"
    # little-data + position ablation runs, then the aggregate tables
    for extra in (["--train_frac", "0.25"], ["--no_pos_feats"], ["--no_weather"], ["--adj", "none"]):
        train.main(args + ["--max_epochs", "1"] + extra)
    train.main(["--model", "persistence", "--data_dir", syn, "--results_dir", res, "--num_workers", "0"])
    assert os.path.isdir(os.path.join(res, "gwn_both_tf0.25_s0")) and os.path.isdir(os.path.join(res, "gwn_both_nopos_s0"))
    aggregate.main(["--results_dir", res, "--data_dir", syn, "--segments", "none"])
    t = os.listdir(os.path.join(res, "tables"))
    for f in ("main.tex", "transitions.tex", "little_data.tex", "position_ablation.tex", "road_type_AUPRC.tex",
              "peak_AUPRC.tex", "rethresh_0.5.tex", "weather_ablation.tex", "summary_all.csv"):
        assert f in t, f
    assert "learning_curve.png" in os.listdir(os.path.join(res, "figures"))


def test_external_prediction_file_is_scored(syn, tmp_path):
    """A model from another package (e.g. fm_adapter) only writes test_preds.npz: evaluate.py must score it."""
    from models import data as D
    mi = D.ModelInput(syn)
    t = mi.anchors("test", 12, [1, 2, 4])
    run = tmp_path / "res" / "fm_fake"; run.mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.savez(run / "test_preds.npz", t_index=t, horizons=np.array([1, 2, 4]),
             pred_score=rng.uniform(size=(len(t), mi.N, 3)).astype(np.float16),
             prob_cong=rng.uniform(size=(len(t), mi.N, 3)).astype(np.float16),
             meta_json=json.dumps({"run_name": "fm_fake", "model": "chronos_gat", "thresh": 0.2}))
    evaluate.main([str(run), "--data_dir", syn])
    _check_run(str(run))
    evaluate.main([str(run), "--data_dir", syn, "--thresh", "0.5"])   # no pred_red -> falls back to prob_cong
    assert "prob_cong" in json.load(open(run / "metrics_t0.5.json"))["score_used"]


def test_node_subset(syn, tmp_path):
    res = str(tmp_path / "res")
    train.main(["--model", "gwn", "--data_dir", syn, "--results_dir", res, "--max_epochs", "1",
                "--node_subset", "15", "--max_train_batches", "3"] + COMMON)
    _check_run(os.path.join(res, "gwn_both_s0"), N=15)


def test_no_weather_run(syn, tmp_path):
    res = str(tmp_path / "res")
    train.main(["--model", "dcrnn", "--data_dir", syn, "--results_dir", res, "--max_epochs", "1", "--no_weather"] + COMMON)
    run = os.path.join(res, "dcrnn_nowx_s0")
    m = _check_run(run)
    assert m["no_weather"] is True
    log = open(os.path.join(run, "log.txt")).read()
    assert "in_dim=38" in log                      # 43 with the 5 synthetic weather variables


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("model", ["gwn", "dcrnn", "stgcn"])
def test_gpu_train_and_predict(syn, tmp_path, model):
    """Guard: on GPU the whole run (train + val/test prediction) must finish and write metrics.json/test_preds.npz
    (a FeatureBuilder moved back to CPU after training once crashed the prediction step on CUDA only)."""
    res = str(tmp_path / "res")
    train.main(["--model", model, "--data_dir", syn, "--results_dir", res, "--max_epochs", "1", "--device", "cuda"]
               + COMMON)
    run = [os.path.join(res, r) for r in os.listdir(res) if os.path.isdir(os.path.join(res, r))][0]
    _check_run(run)
