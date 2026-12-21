"""
model_input_io.py: read the X array of phase1/output2/model_input/, which is stored in time parts
(X_part_000.npy, X_part_001.npy, ...; see X_index.json) because Google Drive refuses ~1 GB files.

    from model_input_io import load_X, assemble_X
    X = load_X(D)                    # lazy; X.shape == (T, N, F); X[t], X[t0:t1], X[t0:t1, nodes, feats]
    assemble_X(D, "/content/X.npy")  # one local X.npy (e.g. on Colab/Kaggle disk), then np.load(..., mmap_mode="r")
"""
import json
import os

import numpy as np


class PartedX:
    """Lazy (T, N, F) view over the X parts. Indexing on the first axis supports an int, a slice
    (any step) or an int array/list; remaining axes are passed through to numpy."""

    def __init__(self, d, mmap=True):
        self.dir = d
        self.index = json.load(open(os.path.join(d, "X_index.json")))
        self.shape = tuple(self.index["shape"])
        self.dtype = np.dtype(self.index["dtype"])
        self.ndim = len(self.shape)
        self.parts = self.index["parts"]
        self.t0 = np.array([p["t0"] for p in self.parts])
        self.t1 = np.array([p["t1"] for p in self.parts])
        mode = "r" if mmap else None
        self._arrs = [np.load(os.path.join(d, p["file"]), mmap_mode=mode) for p in self.parts]
        for p, a in zip(self.parts, self._arrs):
            assert a.shape == (p["t1"] - p["t0"],) + self.shape[1:], (p, a.shape)
        assert self.t0[0] == 0 and self.t1[-1] == self.shape[0] and (self.t0[1:] == self.t1[:-1]).all()

    def __len__(self):
        return self.shape[0]

    def _rows(self, ts):
        """ts: sorted-or-not int array of time indices -> (len(ts), N, F) array."""
        out = np.empty((len(ts),) + self.shape[1:], self.dtype)
        k = np.searchsorted(self.t1, ts, side="right")
        for pk in np.unique(k):
            sel = np.flatnonzero(k == pk)
            out[sel] = self._arrs[pk][ts[sel] - self.t0[pk]]
        return out

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        k0, rest = key[0], key[1:]
        T = self.shape[0]
        if isinstance(k0, (int, np.integer)):
            t = int(k0) + T if k0 < 0 else int(k0)
            if not 0 <= t < T:
                raise IndexError(k0)
            pk = int(np.searchsorted(self.t1, t, side="right"))
            return self._arrs[pk][(t - self.t0[pk],) + rest]
        if isinstance(k0, slice):
            a, b, s = k0.indices(T)
            if s == 1:
                pieces = []
                for pk in range(len(self.parts)):
                    lo, hi = max(a, self.t0[pk]), min(b, self.t1[pk])
                    if lo < hi:
                        pieces.append(self._arrs[pk][(slice(lo - self.t0[pk], hi - self.t0[pk]),) + rest])
                if not pieces:
                    return np.empty((0,) + self.shape[1:], self.dtype)[(slice(None),) + rest]
                return pieces[0].copy() if len(pieces) == 1 else np.concatenate(pieces, 0)
            ts = np.arange(a, b, s)
        else:
            ts = np.asarray(k0)
            if ts.dtype == bool:
                ts = np.flatnonzero(ts)
            ts = np.where(ts < 0, ts + T, ts)
        return self._rows(ts)[(slice(None),) + rest]

    def __array__(self, dtype=None, copy=None):
        a = self[:]
        return a.astype(dtype) if dtype is not None else a


def load_X(d, mmap=True):
    """Lazy X over the parts in model_input dir `d` (a single X.npy there is used if present)."""
    if not os.path.exists(os.path.join(d, "X_index.json")) and os.path.exists(os.path.join(d, "X.npy")):
        return np.load(os.path.join(d, "X.npy"), mmap_mode="r" if mmap else None)
    return PartedX(d, mmap)


def assemble_X(d, out_path):
    """Concatenate the parts into one .npy at out_path, part by part (low memory). Returns out_path."""
    X = PartedX(d, mmap=True)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=X.dtype, shape=X.shape)
    for p, a in zip(X.parts, X._arrs):
        out[p["t0"]:p["t1"]] = a
    out.flush()
    del out
    return out_path
