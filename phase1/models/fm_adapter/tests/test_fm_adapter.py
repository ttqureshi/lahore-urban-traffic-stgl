"""Unit tests for the FM + adapter package (CPU, synthetic data).

  cd phase1 && python -m pytest models/fm_adapter/tests -q            # fast tests
  FM_SMOKE=1 python -m pytest models/fm_adapter/tests -q              # + end-to-end with chronos-bolt-tiny
"""
import os
import types

import numpy as np
import pytest
import torch

from models import data as D
from models.make_synthetic import make
from models.fm_adapter import train_adapter as TA
from models.fm_adapter.common import context, load_mi, prob_exceed, select_anchors
from models.fm_adapter.model import focal_bce

H = [1, 2, 4]


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make(str(tmp_path_factory.mktemp("syn")), N=40, T=300, seed=3)


@pytest.fixture(scope="module")
def mi(syn):
    m = load_mi(syn)
    m.X = np.array(m.X)            # in memory so tests can perturb it
    m.mask = np.array(m.mask)
    return m


class FakeCache:
    def __init__(self, mi, anchors, k=8, L=96, seed=0):
        rng = np.random.default_rng(seed)
        self.steps = np.asarray(anchors); self.pos = {int(t): i for i, t in enumerate(self.steps)}
        S, N = len(self.steps), mi.N
        self.rep = rng.normal(size=(S, N, 2 * k)).astype(np.float16)
        q = np.sort(rng.uniform(0, 1, (S, N, 3, 9)), -1).astype(np.float16)
        q[:, :3] = np.nan                                    # some nodes without FM context
        self.qc, self.qr = q, q.copy()
        self.nobs = rng.integers(0, 97, (S, N)).astype(np.uint8)
        self.L = L


def args(**kw):
    base = dict(no_pos_feats=False, thresh=0.2, no_red_q=False, horizons=H, adapter="gat", graph="both",
                hidden=32, layers=2, heads=4, dropout=0.0, edge_drop=0.0, knn=4, no_rep=False,
                gamma=2.0, red_weight=0.5, lam=1.0, no_weather=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


# ------------------------------------------------------------------ windows / runs
def test_context_never_crosses_runs_or_future(mi):
    T = mi.T
    stepval = np.repeat(np.arange(T, dtype=np.float32)[:, None], mi.N, 1)  # value = its own step index
    an = select_anchors(mi, 12, H, 1, 1, 1)
    assert sum(len(v) for v in an.values()) > 0
    for sp, A in an.items():
        s, e = mi.split[sp]
        for t in A:
            assert s <= t - 11 and t + 4 < e
            assert mi.run_index[t - 11] == mi.run_index[t + 4]        # whole window + targets in one run
            ctx = context(stepval, mi.run_index, int(t), 96)
            used = ctx[np.isfinite(ctx)].astype(int)
            assert (used <= t).all()                                   # only past/present
            assert (mi.run_index[used] == mi.run_index[t]).all()       # never from another run
    # a context right after a run break must be NaN before the break
    breaks = np.nonzero(np.diff(mi.run_index))[0] + 1
    t = int(breaks[0]) + 3
    ctx = context(stepval, mi.run_index, t, 96)
    assert np.isnan(ctx[:, :-4]).all() and np.isfinite(ctx[:, -4:]).all()


# ------------------------------------------------------------------------ masking
def test_loss_ignores_invalid_cells(mi):
    torch.manual_seed(0)
    norm = D.compute_norm(mi)
    fb = D.FeatureBuilder(mi, norm)
    B, N = 3, mi.N
    y_mask = torch.rand(B, 3, N) > 0.4
    y_cong = torch.rand(B, 3, N); y_red = torch.rand(B, 3, N)
    y_cong[torch.rand(B, 3, N) < 0.1] = float("nan")
    out = {"reg": torch.rand(B, 3, N), "red": torch.rand(B, 3, N), "logit": torch.randn(B, 3, N)}
    b = {"y_mask": y_mask, "y_cong": y_cong, "y_red": y_red}
    l1, _ = TA.losses(out, b, fb, args(), 3.0, 1.0)
    vr, vc, _ = fb.targets(b, 0.2)
    b2 = {k: v.clone() for k, v in b.items()}
    bad = ~(y_mask & fb.node_keep.view(1, 1, -1))                     # mask False or node dropped
    b2["y_cong"][bad] = 1e6; b2["y_red"][bad] = -1e6                   # garbage where invalid
    l2, _ = TA.losses(out, b2, fb, args(), 3.0, 1.0)
    assert torch.isfinite(l1) and torch.allclose(l1, l2)
    # nothing valid -> zero loss, no NaN
    b3 = dict(b, y_mask=torch.zeros_like(y_mask))
    l3, _ = TA.losses(out, b3, fb, args(), 3.0, 1.0)
    assert float(l3) == 0.0
    # focal BCE reads labels only where valid
    lab = (torch.rand(B, 3, N) > 0.5).float(); lab2 = lab.clone(); lab2[~vc] = 1 - lab2[~vc]
    assert torch.allclose(focal_bce(out["logit"], lab, vc), focal_bce(out["logit"], lab2, vc))


# --------------------------------------------------------------------- no leakage
def test_no_future_leakage(mi):
    an = select_anchors(mi, 12, H, 1, 1, 1)["train"][:6]
    cache = FakeCache(mi, an)
    norm = D.compute_norm(mi)
    a = args()
    torch.manual_seed(0)
    model = TA.Wrapper(mi, norm, cache, a).eval()
    ds = TA.CachedDataset(mi, cache, an, H)
    t = int(an[2])
    b1 = ds[2]
    X0 = mi.X.copy(); M0 = mi.mask.copy()
    try:
        mi.X[t + 1:] = np.random.default_rng(1).uniform(0, 1, mi.X[t + 1:].shape).astype(np.float16)
        mi.mask[t + 1:] = ~mi.mask[t + 1:]
        b2 = ds[2]
        for k in ("x", "m", "tf", "w", "gap", "now_red", "now_mask", "rep", "qc", "qr", "nobs"):
            assert torch.equal(torch.nan_to_num(b1[k].float()), torch.nan_to_num(b2[k].float())), k
        assert not torch.equal(torch.nan_to_num(b1["y_cong"]), torch.nan_to_num(b2["y_cong"]))  # targets did change
        coll = lambda b: {k: (v[None] if torch.is_tensor(v) else v) for k, v in b.items()}  # noqa: E731
        with torch.no_grad():
            o1, o2 = model(coll(b1)), model(coll(b2))
        for k in o1:
            assert torch.allclose(o1[k], o2[k]), k
        # FM contexts only read steps <= t
        s1 = np.where(M0, X0[..., 5].astype(np.float32), np.nan)
        s2 = np.where(mi.mask, mi.X[..., 5].astype(np.float32), np.nan)
        np.testing.assert_array_equal(context(s1, mi.run_index, t, 96), context(s2, mi.run_index, t, 96))
    finally:
        mi.X[:] = X0; mi.mask[:] = M0


def test_state_heads_and_mlp_budget(mi):
    an = select_anchors(mi, 12, H, 1, 1, 1)["train"][:4]
    cache = FakeCache(mi, an)
    norm = D.compute_norm(mi)
    g = TA.Wrapper(mi, norm, cache, args(adapter="gat", graph="map"))
    m = TA.Wrapper(mi, norm, cache, args(adapter="mlp", graph="map"))
    pg, pm = sum(p.numel() for p in g.parameters()), sum(p.numel() for p in m.parameters())
    assert abs(pg - pm) / pg < 0.05
    b = torch.utils.data.default_collate([TA.CachedDataset(mi, cache, an, H)[i] for i in range(2)])
    st = g.now_state(b)
    assert set(st.unique().tolist()) <= {0, 1, 2}
    unk = ~(b["now_mask"] & torch.isfinite(b["now_red"]) & g.fb.node_keep[None])
    assert (st[unk] == 2).all()


def test_no_weather_drops_weather_only(mi):
    an = select_anchors(mi, 12, H, 1, 1, 1)["train"][:4]
    cache = FakeCache(mi, an)
    norm = D.compute_norm(mi)
    torch.manual_seed(0)
    full = TA.Wrapper(mi, norm, cache, args(graph="map")).eval()
    torch.manual_seed(0)
    nowx = TA.Wrapper(mi, norm, cache, args(graph="map", no_weather=True)).eval()
    W = mi.weather.shape[-1]
    assert W > 0 and len(full.keep_cols) - len(nowx.keep_cols) == W
    assert not set(nowx.keep_cols.tolist()) & set(full.weather_cols)
    # weather columns of FeatureBuilder.inputs are exactly the standardised weather
    b = torch.utils.data.default_collate([TA.CachedDataset(mi, cache, an, H)[i] for i in range(2)])
    b2 = dict(b, w=b["w"] + 5.0)
    x1, x2 = full.fb.inputs(b)[:, -1], full.fb.inputs(b2)[:, -1]
    changed = (x1 - x2).abs().amax((0, 1)) > 1e-6
    assert changed.nonzero().flatten().tolist() == full.weather_cols
    with torch.no_grad():
        o1, o2 = nowx(b), nowx(b2)
        f1, f2 = full(b), full(b2)
    for k in o1:
        assert torch.allclose(o1[k], o2[k]), k            # no_weather: output ignores weather
    assert not torch.allclose(f1["logit"], f2["logit"])   # default model does use weather


def test_prob_exceed():
    q = np.sort(np.random.default_rng(0).uniform(0, 1, (50, 9)), -1)
    p1, p2 = prob_exceed(q, 0.2), prob_exceed(q, 0.6)
    assert ((p1 >= p2 - 1e-6)).all() and (p1 >= 0).all() and (p1 <= 1).all()
    assert prob_exceed(np.full((1, 9), 0.9), 0.2)[0] > 0.9 and prob_exceed(np.full((1, 9), 0.0), 0.2)[0] < 0.1


# ------------------------------------------------------------------- end-to-end
@pytest.mark.skipif(not os.environ.get("FM_SMOKE"), reason="set FM_SMOKE=1 (downloads chronos-bolt-tiny)")
def test_end_to_end(syn, tmp_path):
    import json
    from models.fm_adapter import fm_cache, zeroshot
    c = fm_cache.main(["--data_dir", syn, "--cache_dir", str(tmp_path / "c"), "--fm", "amazon/chronos-bolt-tiny",
                       "--pca_k", "8", "--pca_fit_steps", "4", "--max_per_split", "12", "--device", "cpu"])
    res = str(tmp_path / "r")
    for extra in (["--adapter", "gat", "--graph", "both"], ["--adapter", "mlp"]):
        TA.main(["--data_dir", syn, "--cache", c, "--results_dir", res, "--max_epochs", "2", "--num_workers", "0",
                 "--batch_size", "4"] + extra)
    zeroshot.main(["bolt", "--data_dir", syn, "--cache", c, "--results_dir", res])
    runs = [r for r in os.listdir(res) if os.path.isdir(os.path.join(res, r))]
    assert len(runs) == 3
    for r in runs:
        z = np.load(os.path.join(res, r, "test_preds.npz"))
        assert z["pred_score"].shape[1:] == (40, 3) and z["pred_score"].dtype == np.float16
        m = json.load(open(os.path.join(res, r, "metrics.json")))
        assert np.isfinite(m["test"]["h1"]["overall"]["mae"])
