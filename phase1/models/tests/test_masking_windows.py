"""Run from phase1/:  python -m pytest models/tests -q"""
import json
import os

import numpy as np
import pytest
import torch

from models import data as D
from models.make_synthetic import make
from models.metrics import block_metrics, evaluate_split, masked_bce, masked_mae, combined_loss


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make(str(tmp_path_factory.mktemp("syn")), N=60, T=300, seed=1)


# ------------------------------------------------------------------ windows
def test_valid_anchors_never_cross_runs():
    rng = np.random.default_rng(0)
    seg = np.repeat(np.arange(30), rng.integers(1, 25, 30))
    run = np.concatenate([[0], np.cumsum(seg[1:] != seg[:-1])])
    P, mh = 12, 4
    a = D.valid_anchors(run, 5, len(seg) - 3, P, mh)
    assert len(a) > 0
    for t in a:
        assert len(set(seg[t - P + 1:t + mh + 1])) == 1
        assert t - P + 1 >= 5 and t + mh < len(seg) - 3
    # completeness: every window inside one run and range is found
    full = [t for t in range(5 + P - 1, len(seg) - 3 - mh) if len(set(seg[t - P + 1:t + mh + 1])) == 1]
    assert list(a) == full


def test_non_contiguous_repeated_ids():
    seg = np.array([0] * 20 + [1] * 20 + [0] * 20)   # id 0 reappears: must still split
    run = np.concatenate([[0], np.cumsum(seg[1:] != seg[:-1])])
    a = D.valid_anchors(run, 0, 60, 12, 4)
    for t in a:
        assert run[t - 11] == run[t + 4]
    assert not any(t - 11 < 40 <= t + 4 for t in a) and not any(t - 11 < 20 <= t + 4 for t in a)


def test_modelinput_windows_and_splits(syn):
    mi = D.ModelInput(syn)
    for sp in ("train", "val", "test"):
        s, e = mi.split[sp]
        for t in mi.anchors(sp, 12, [1, 2, 4]):
            assert s <= t - 11 and t + 4 < e
            assert len(set(mi.segment_id[t - 11:t + 5])) == 1


def test_inclusive_split_parsed(tmp_path):
    d = make(str(tmp_path / "s"), N=20, T=200, inclusive_split=True)
    mi = D.ModelInput(d)
    assert mi.split["train"][1] == mi.split["val"][0] and mi.split["val"][1] == mi.split["test"][0]
    assert mi.split["test"][1] == 200


def test_time_info_fallback_from_time_feats(tmp_path):
    d = make(str(tmp_path / "s"), N=20, T=200, with_timestamps=False)
    d2 = make(str(tmp_path / "s2"), N=20, T=200, with_timestamps=True)
    h1, w1, src = D.ModelInput(d).time_info()
    h2, w2, _ = D.ModelInput(d2).time_info()
    assert "time_feats" in src
    diff = np.abs(h1 - h2); diff = np.minimum(diff, 24 - diff)
    assert diff.max() < 1e-3 and (w1 == w2).all()


# ------------------------------------------------------------------ masking
def test_masked_losses_ignore_invalid_cells():
    torch.manual_seed(0)
    pred = torch.randn(4, 3, 50, requires_grad=True)
    tgt = torch.rand(4, 3, 50)
    valid = torch.rand(4, 3, 50) > 0.5
    tgt_bad = tgt.clone(); tgt_bad[~valid] = float("nan")
    tgt_huge = tgt.clone(); tgt_huge[~valid] = 1e6
    l1 = masked_mae(pred, tgt, valid); l2 = masked_mae(pred, tgt_bad, valid); l3 = masked_mae(pred, tgt_huge, valid)
    assert torch.isfinite(l2) and torch.allclose(l1, l2) and torch.allclose(l1, l3)
    l2.backward()
    assert (pred.grad[~valid] == 0).all() and (pred.grad[valid] != 0).any()
    pred.grad = None
    lab = (tgt > 0.5).float(); lab_bad = lab.clone(); lab_bad[~valid] = float("nan")
    b1 = masked_bce(pred, lab, valid); b2 = masked_bce(pred, lab_bad, valid)
    assert torch.isfinite(b2) and torch.allclose(b1, b2)
    b2.backward()
    assert (pred.grad[~valid] == 0).all()
    # nothing valid -> zero loss, zero grad, no NaN
    z = masked_mae(pred, tgt_bad, torch.zeros_like(valid))
    assert float(z) == 0.0


def test_feature_builder_targets_respect_mask_and_keep(syn):
    mi = D.ModelInput(syn)
    fb = D.FeatureBuilder(mi, D.compute_norm(mi))
    ld = D.make_loader(mi, mi.anchors("train", 12, [1, 2, 4])[:8], 12, [1, 2, 4], 8)
    b = next(iter(ld))
    vr, vc, lab = fb.targets(b, 0.2)
    keep = torch.as_tensor(mi.node_keep)
    assert not (vr & ~b["y_mask"]).any() and not (vc & ~b["y_mask"]).any()
    assert not vr[:, :, ~keep].any()
    assert torch.isfinite(b["y_cong"][vr]).all() and torch.isfinite(b["y_red"][vc]).all()
    # combined loss is finite although targets contain NaN
    H = 3
    out = {"reg": torch.zeros_like(b["y_cong"]), "red": torch.zeros_like(b["y_red"]), "logit": torch.zeros_like(b["y_red"])}
    assert torch.isnan(b["y_cong"]).any()
    l, _ = combined_loss(out, b, vr, vc, lab, H)
    assert torch.isfinite(l)
    # inputs: no NaN reach the model
    x = fb.inputs(b)
    assert torch.isfinite(x).all() and x.shape[-1] == fb.in_dim


def test_block_metrics_ignore_invalid_cells():
    rng = np.random.default_rng(0)
    A, N = 30, 40
    y_c, y_r, now = rng.uniform(size=(A, N)), rng.uniform(size=(A, N)), rng.uniform(size=(A, N))
    pr, sc = rng.uniform(size=(A, N)), rng.uniform(size=(A, N))
    vr, vc, nv = rng.uniform(size=(A, N)) > .4, rng.uniform(size=(A, N)) > .4, rng.uniform(size=(A, N)) > .4
    m1 = block_metrics(pr, sc, y_c, y_r, vr, vc, now, nv, 0.5, 0.5)
    y_c2, y_r2, now2 = y_c.copy(), y_r.copy(), now.copy()
    y_c2[~vr] = np.nan; y_r2[~vc] = 7.0; now2[~nv] = np.nan
    m2 = block_metrics(pr, sc, y_c2, y_r2, vr, vc, now2, nv, 0.5, 0.5)
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


def test_evaluate_split_ignores_masked_cells(syn, tmp_path):
    mi = D.ModelInput(syn, in_memory=True)
    anch = mi.anchors("test", 12, [1, 2, 4])
    rng = np.random.default_rng(0)
    reg = rng.uniform(size=(len(anch), 3, mi.N)).astype(np.float16)
    sc = rng.uniform(size=(len(anch), 3, mi.N)).astype(np.float16)
    r1 = evaluate_split(mi, anch, [1, 2, 4], reg, sc, 0.2, [0.5] * 3, np.load(os.path.join(syn, "road_type.npy")))
    X = np.array(mi.X)
    X[~mi.mask] = np.float16(0.987)                 # garbage in every masked cell
    X[:, ~mi.node_keep] = np.float16(0.123)          # and in dropped nodes
    mi.X = X
    r2 = evaluate_split(mi, anch, [1, 2, 4], reg, sc, 0.2, [0.5] * 3, np.load(os.path.join(syn, "road_type.npy")))
    assert json.dumps(r1, sort_keys=True, default=float) == json.dumps(r2, sort_keys=True, default=float)


def test_chunked_X_matches_single_file(syn, tmp_path):
    """Drive cannot hold X.npy > 1 GB: X_part_*.npy chunks must read identically."""
    X = np.load(os.path.join(syn, "X.npy"))
    d = tmp_path / "chunks"; d.mkdir()
    import shutil
    for f in os.listdir(syn):
        if f != "X.npy":
            shutil.copy(os.path.join(syn, f), d / f)
    cuts = [0, 70, 71, 200, X.shape[0]]
    for i in range(len(cuts) - 1):
        np.save(d / f"X_part_{i:03d}.npy", X[cuts[i]:cuts[i + 1]])
    C = D.load_X(str(d))
    assert C.shape == X.shape
    eq = lambda a, b: np.array_equal(a, b, equal_nan=True)  # noqa: E731
    assert eq(C[5], X[5]) and eq(C[60:80], X[60:80]) and eq(C[0:300], X)
    idx = np.array([[3, 70, 71], [199, 200, 250]])
    assert eq(C[idx], X[idx]) and eq(C[np.array([71, 3, 250])][:, :, 6], X[np.array([71, 3, 250])][:, :, 6])
    assert eq(C[:, [1, 5]], X[:, [1, 5]]) and eq(C[60:80, :, 5], X[60:80, :, 5])
    mi = D.ModelInput(str(d)); mi2 = D.ModelInput(syn)
    a = mi.anchors("test", 12, [1, 2, 4])
    from models.metrics import gather_feature
    assert eq(gather_feature(mi.X, a + 2, 6), gather_feature(mi2.X, a + 2, 6))
    out = D.assemble_X(str(d), str(tmp_path / "X_local.npy"))
    assert eq(np.load(out), X)
    assert eq(np.asarray(D.load_X(str(d), mmap=False)), X)


def test_no_weather_drops_only_weather(syn):
    mi = D.ModelInput(syn)
    norm = D.compute_norm(mi)
    fb_w, fb_nw = D.FeatureBuilder(mi, norm), D.FeatureBuilder(mi, norm, use_weather=False)
    W = mi.weather.shape[-1]
    assert W > 0 and fb_w.in_dim - fb_nw.in_dim == W
    b = next(iter(D.make_loader(mi, mi.anchors("train", 12, [1, 2, 4])[:4], 12, [1, 2, 4], 4)))
    xw, xn = fb_w.inputs(b), fb_nw.inputs(b)
    # layout: [F values, F flags, mask, time feats, (weather), gap, static]
    k = 2 * fb_w.F + 1 + fb_w.n_tf
    assert torch.equal(xw[..., :k], xn[..., :k]) and torch.equal(xw[..., k + W:], xn[..., k:])
    b2 = dict(b); b2["w"] = b["w"] + 100.0                  # weather changes -> no_weather input unchanged
    assert torch.equal(fb_nw.inputs(b2), xn) and not torch.equal(fb_w.inputs(b2), xw)
