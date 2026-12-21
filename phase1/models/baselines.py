"""Non-learned baselines (CPU).

persistence : last valid value inside the input window (mask True and finite);
              if the segment was never seen in the window, its train mean.
              Class score = last red_share, decision cut = THRESH (i.e. "the
              state stays what it was").
hist_avg    : mean per (segment, 15-min time-of-day bin, weekday/weekend)
              over the TRAIN range only, using only valid cells. Score =
              empirical P(congested) in that cell; empty cells fall back to the
              segment's train mean.
"""
from __future__ import annotations

import numpy as np
import torch


class HistAvg:
    def __init__(self, mi, thresh, n_bins=96):
        self.n_bins = n_bins
        hour, weekend, self.time_src = mi.time_info()
        self.bin = np.minimum((hour / 24 * n_bins).astype(np.int64), n_bins - 1)
        self.we = weekend.astype(np.int64)
        s, e = mi.split["train"]
        N = mi.N
        sums = np.zeros((3, N, n_bins, 2)); cnt = np.zeros((2, N, n_bins, 2))
        for c in range(s, e, 200):
            idx = np.arange(c, min(c + 200, e))
            xx = np.asarray(mi.X[c:c + len(idx)][:, :, [mi.i_cong, mi.i_red]], np.float64)
            m = np.asarray(mi.mask[c:c + len(idx)])
            b, w = self.bin[idx], self.we[idx]
            for k, (j, sl) in enumerate(((0, 0), (1, 1))):
                v = m & np.isfinite(xx[..., sl])
                val = np.where(v, xx[..., sl], 0.0)
                for tt in range(len(idx)):
                    sums[k, :, b[tt], w[tt]] += val[tt]
                    cnt[k, :, b[tt], w[tt]] += v[tt]
                    if k == 1:
                        sums[2, :, b[tt], w[tt]] += (val[tt] >= thresh) & v[tt]
        node_c = sums[0].sum((1, 2)) / np.maximum(cnt[0].sum((1, 2)), 1)
        node_r = sums[1].sum((1, 2)) / np.maximum(cnt[1].sum((1, 2)), 1)
        node_p = sums[2].sum((1, 2)) / np.maximum(cnt[1].sum((1, 2)), 1)
        f = lambda sm, ct, fb: np.where(ct > 0, sm / np.maximum(ct, 1), fb[:, None, None]).astype(np.float32)  # noqa: E731
        self.cong = f(sums[0], cnt[0], node_c)
        self.red = f(sums[1], cnt[1], node_r)
        self.prob = f(sums[2], cnt[1], node_p)

    def predict(self, anchors, horizons):
        A, H = len(anchors), len(horizons)
        out = {k: np.empty((A, H, self.cong.shape[0]), np.float16) for k in ("reg", "red", "prob")}
        for hi, h in enumerate(horizons):
            ti = np.asarray(anchors) + h
            b, w = self.bin[ti], self.we[ti]
            out["reg"][:, hi] = self.cong[:, b, w].T
            out["red"][:, hi] = self.red[:, b, w].T
            out["prob"][:, hi] = self.prob[:, b, w].T
        return out


@torch.no_grad()
def persistence_predict(fb, loader, H):
    regs, reds = [], []
    for b in loader:
        c, _, r, _ = fb.last_observed(b)
        regs.append(c.unsqueeze(1).expand(-1, H, -1).numpy().astype(np.float16))
        reds.append(r.unsqueeze(1).expand(-1, H, -1).numpy().astype(np.float16))
    reg = np.concatenate(regs); red = np.concatenate(reds)
    return {"reg": reg, "red": red, "prob": red.copy()}
