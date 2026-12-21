"""Run FROZEN Chronos-Bolt once and cache its outputs per (anchor step, node).

  python -m models.fm_adapter.fm_cache --data_dir <model_input> --cache_dir <local disk>/fm_cache \
      --fm amazon/chronos-bolt-small --L 96 --train_every 2

What is cached (float16 memmaps, resumable; written in `<cache_dir>/<tag>/`):
  steps.npy  (S,)          anchor step indices t (train sampled every k-th, all val/test anchors)
  split.npy  (S,)          0 train / 1 val / 2 test
  rep.npy    (S,N,2k)      encoder representation of the cong_score context:
                           [mean-pool over observed patches ‖ last token ([REG])], each reduced
                           from d_model to k dims by a PCA fitted on TRAIN steps only (k=0: no PCA)
  qc.npy     (S,N,3,9)     Chronos-Bolt quantiles (0.1..0.9) of cong_score at t+1, t+2, t+4
  qr.npy     (S,N,3,9)     same for red_share (used by the zero-shot runner and as adapter input)
  nobs.npy   (S,N) uint8   number of observed context points (0 = no context)

Chronos-Bolt and missing values: Bolt builds an observation mask from NaN, scales each
series by its nan-mean / nan-std (instance scaling), zeroes unobserved values inside a
patch, appends the mask to the patch, and drops fully-unobserved patches from attention.
So NaN is the right encoding of "unknown". Degenerate contexts are handled explicitly:
  * all-NaN context  -> quantiles stored as NaN, representation 0, nobs = 0 (the adapter
                        falls back to the node's train mean and sees a "no FM" flag);
  * constant context (incl. all-zero) -> Bolt scale would be eps=1e-5; we overwrite the
                        quantiles with the constant itself (persistence), avoiding eps noise.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from .common import QLEV, context, load_mi, load_series, select_anchors

H_STEPS = (1, 2, 4)


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--fm", default="amazon/chronos-bolt-small",
                   help="amazon/chronos-bolt-{tiny,mini,small,base}")
    p.add_argument("--L", type=int, default=96, help="context length (steps)")
    p.add_argument("--P_anchor", type=int, default=12, help="anchor rule = models.train P (same test set)")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--train_every", type=int, default=2)
    p.add_argument("--val_every", type=int, default=1)
    p.add_argument("--test_every", type=int, default=1)
    p.add_argument("--max_per_split", type=int, default=0, help="smoke test: cap anchors per split")
    p.add_argument("--pca_k", type=int, default=64, help="dims per pooled vector after PCA (0 = keep d_model)")
    p.add_argument("--pca_fit_steps", type=int, default=48)
    p.add_argument("--anchors_per_batch", type=int, default=4, help="anchors per forward (x 2N series)")
    p.add_argument("--node_subset", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="ignore the free-disk check")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"],
                   help="fp16 = autocast on GPU (~2-4x faster on T4); any batch with non-finite output is redone in fp32")
    p.add_argument("--stage", default="all", choices=["all", "prepare", "run", "merge"],
                   help="prepare = PCA + allocate files (once); run = compute this --shard; merge = mark complete. "
                        "'all' = prepare (if needed) + run + merge, for a single process")
    p.add_argument("--shard", default="0/1", help="i/n: this process computes block i of n (e.g. 0/2 on cuda:0, 1/2 on cuda:1)")
    return p.parse_args(argv)


def cache_tag(fm, L, k):
    return f"{fm.split('/')[-1]}_L{L}_k{k}"


def load_bolt(name, device):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(name, device_map=str(device), dtype=torch.float32)
    model = pipe.model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    return pipe, model


@torch.no_grad()
def bolt_forward(model, ctx, n_embed):
    """ctx (B,L) float32 with NaN. Returns pooled (n_embed,d) mean, (n_embed,d) last, quantiles (B,9,P).

    Only the first n_embed rows get pooled representations (the cong_score series).
    """
    B = ctx.shape[0]
    hidden, loc_scale, input_embeds, attn = model.encode(context=ctx)
    seq = model.decode(input_embeds, attn, hidden)
    cc = model.chronos_config
    P = cc.prediction_length
    q = model.output_patch_embedding(seq).view(B, model.num_quantiles, P)
    q = model.instance_norm.inverse(q.view(B, -1), loc_scale).view(B, model.num_quantiles, P)
    h = hidden[:n_embed].float()
    a = attn[:n_embed].float()
    if cc.use_reg_token:
        last = h[:, -1]
        h, a = h[:, :-1], a[:, :-1]
    else:
        last = h[:, -1]
    mean = (h * a[..., None]).sum(1) / a.sum(1, keepdim=True).clamp_min(1.0)
    return mean, last, q


def fm_outputs(model, ctx_c, ctx_r, hsteps, qidx, fp16=False):
    """Run Bolt on cong (with embeddings) + red contexts. Returns numpy mean,last,qc,qr,nobs."""
    n = ctx_c.shape[0]
    dev = next(model.parameters()).device
    ctx = torch.from_numpy(np.concatenate([ctx_c, ctx_r])).to(dev)
    if fp16 and dev.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            mean, last, q = bolt_forward(model, ctx, n)
        mean, last, q = mean.float(), last.float(), q.float()
        if not (torch.isfinite(mean).all() and torch.isfinite(last).all() and torch.isfinite(q).all()):
            fm_outputs.n_fallback = getattr(fm_outputs, "n_fallback", 0) + 1
            mean, last, q = bolt_forward(model, ctx, n)      # fp16 overflow: redo this batch in fp32
    else:
        mean, last, q = bolt_forward(model, ctx, n)
    q = q[:, qidx][:, :, [h - 1 for h in hsteps]].transpose(1, 2).cpu().numpy()   # (2n,H,9)
    qc, qr = q[:n], q[n:]
    out_q = []
    for c, qq in ((ctx_c, qc), (ctx_r, qr)):
        fin = np.isfinite(c)
        nob = fin.sum(1)
        cmin = np.where(fin, c, np.inf).min(1); cmax = np.where(fin, c, -np.inf).max(1)
        const = (nob > 0) & (cmax - cmin < 1e-6)
        qq = np.clip(qq, 0, 1)
        qq[const] = cmin[const][:, None, None]
        qq[nob == 0] = np.nan
        out_q.append(qq)
    nobs = np.isfinite(ctx_c).sum(1)
    mean, last = mean.cpu().numpy(), last.cpu().numpy()
    mean[nobs == 0] = 0; last[nobs == 0] = 0
    return mean, last, out_q[0], out_q[1], nobs


def _files(out, S, N, k, H, mode):
    om = np.lib.format.open_memmap
    return (om(os.path.join(out, "rep.npy"), mode, np.float16, (S, N, 2 * k)),
            om(os.path.join(out, "qc.npy"), mode, np.float16, (S, N, H, 9)),
            om(os.path.join(out, "qr.npy"), mode, np.float16, (S, N, H, 9)),
            om(os.path.join(out, "nobs.npy"), mode, np.uint8, (S, N)))


def main(argv=None):
    """Stages (so two GPUs can share one PCA and write disjoint rows of the same memmaps):
      prepare : choose steps, fit PCA on train steps, allocate rep/qc/qr/nobs (.npy memmaps), write meta
      run     : compute rows of block --shard i/n; resumable (progress_shard<i>of<n>.json)
      merge   : check every shard is complete; write progress.json {"complete": true}
    """
    a = get_args(argv)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    si, sn = (int(x) for x in a.shard.split("/"))
    assert 0 <= si < sn
    out = os.path.join(a.cache_dir, cache_tag(a.fm, a.L, a.pca_k))
    os.makedirs(out, exist_ok=True)
    log = lambda *m: print(time.strftime("%H:%M:%S"), f"[shard {si}/{sn}]", *m, flush=True)  # noqa: E731
    H = len(a.horizons)
    meta_p, pca_p = os.path.join(out, "meta.json"), os.path.join(out, "pca.npz")

    if a.stage == "merge":
        with open(meta_p) as fh:
            meta = json.load(fh)
        n = meta.get("n_shards", sn)
        missing = []
        for i in range(n):
            pp = os.path.join(out, f"progress_shard{i}of{n}.json")
            ok = os.path.exists(pp) and json.load(open(pp)).get("complete")
            if not ok:
                missing.append(i)
        if missing:
            raise SystemExit(f"shards not complete: {missing} (re-run --stage run --shard i/{n})")
        with open(os.path.join(out, "progress.json"), "w") as fh:
            json.dump({"S": meta["S"], "N": meta["N"], "done": meta["S"], "complete": True}, fh)
        log(f"merged {n} shards -> {out} "
            f"({sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e9:.2f} GB)")
        return out

    mi = load_mi(a.data_dir, a.node_subset, a.seed, log)
    anchors = select_anchors(mi, a.P_anchor, a.horizons, a.train_every, a.val_every, a.test_every, a.max_per_split)
    steps = np.concatenate([anchors["train"], anchors["val"], anchors["test"]])
    split = np.concatenate([np.full(len(anchors[s]), i, np.int8) for i, s in enumerate(("train", "val", "test"))])
    S, N = len(steps), mi.N
    pipe, model = load_bolt(a.fm, dev)
    d = model.config.d_model
    k = a.pca_k if a.pca_k else d
    qlev = [float(x) for x in pipe.quantiles] if hasattr(pipe, "quantiles") else QLEV
    qidx = [int(np.argmin(np.abs(np.asarray(qlev) - q))) for q in QLEV]
    fp16 = a.dtype == "fp16"
    log(f"FM {a.fm} d_model={d} k={k} dtype={a.dtype} device={dev} | steps train={len(anchors['train'])} "
        f"val={len(anchors['val'])} test={len(anchors['test'])} S={S} N={N}")
    log("loading cong_score / red_share series ...")
    t0 = time.time()
    cong, red = load_series(mi)
    run_index = mi.run_index
    log(f"  loaded in {time.time() - t0:.0f}s")

    # ------------------------------------------------------------- prepare
    if a.stage in ("prepare", "all") and not (os.path.exists(meta_p) and os.path.exists(os.path.join(out, "nobs.npy"))):
        bytes_per = 2 * (2 * k) + 2 * 2 * H * 9 + 1
        need = S * N * bytes_per
        free = shutil.disk_usage(out).free
        log(f"CACHE SIZE ESTIMATE: {need / 1e9:.2f} GB ({bytes_per} B per node-step); free on disk {free / 1e9:.1f} GB")
        if need > 0.95 * free and not a.force:
            raise SystemExit("not enough free disk for the cache (use --train_every larger, --pca_k smaller, or --force)")
        if a.pca_k and not os.path.exists(pca_p):            # PCA fitted on TRAIN anchors only, once
            rng = np.random.default_rng(a.seed)
            tr = anchors["train"]
            fit = rng.choice(tr, size=min(a.pca_fit_steps, len(tr)), replace=False)
            M, Ls = [], []
            for t in fit:
                mean, last, _, _, nobs = fm_outputs(model, context(cong, run_index, t, a.L),
                                                    context(red, run_index, t, a.L), a.horizons, qidx)
                M.append(mean[nobs > 0]); Ls.append(last[nobs > 0])
            pca = {}
            for name, X in (("mean", np.concatenate(M)), ("last", np.concatenate(Ls))):
                X = X.astype(np.float64)
                mu = X.mean(0); C = np.cov((X - mu).T)
                ev, V = np.linalg.eigh(C)
                order = np.argsort(ev)[::-1][:k]
                pca[f"{name}_mu"], pca[f"{name}_W"] = mu, V[:, order]
                pca[f"{name}_sd"] = np.sqrt(np.maximum(ev[order], 1e-12))
                pca[f"{name}_explained"] = ev[order].sum() / ev.sum()
                log(f"PCA {name}: {X.shape[0]} rows, top-{k} explain {pca[f'{name}_explained']:.3f} of variance")
            np.savez(pca_p + ".tmp.npz", **pca); os.replace(pca_p + ".tmp.npz", pca_p)
        for f in _files(out, S, N, k, H, "w+"):
            f.flush()
        np.save(os.path.join(out, "steps.npy"), steps); np.save(os.path.join(out, "split.npy"), split)
        meta = {"fm": a.fm, "L": a.L, "k": k, "d_model": d, "pca": bool(a.pca_k), "horizons": a.horizons,
                "quantiles": QLEV, "P_anchor": a.P_anchor, "train_every": a.train_every, "val_every": a.val_every,
                "test_every": a.test_every, "S": S, "N": N, "n_shards": sn,
                "node_ids": mi.node_ids.tolist() if a.node_subset else None, "bytes_estimate": need, "seed": a.seed}
        with open(meta_p, "w") as fh:
            json.dump(meta, fh, indent=1)
        log(f"prepared {out}")
        if a.stage == "prepare":
            return out

    # ----------------------------------------------------------------- run
    if not os.path.exists(meta_p):
        raise SystemExit(f"{out} is not prepared: run --stage prepare first (same flags)")
    with open(meta_p) as fh:
        meta = json.load(fh)
    assert meta["S"] == S and meta["N"] == N and np.array_equal(np.load(os.path.join(out, "steps.npy")), steps), \
        "cache was prepared with different settings: use the same flags for every stage/shard"
    if meta.get("n_shards") != sn:
        meta["n_shards"] = sn
        with open(meta_p, "w") as fh:
            json.dump(meta, fh, indent=1)
    if a.pca_k:
        pz = np.load(pca_p)
        proj = lambda X, n: ((X - pz[f"{n}_mu"]) @ pz[f"{n}_W"]) / pz[f"{n}_sd"]  # noqa: E731  (whitened)
    else:
        proj = lambda X, n: X  # noqa: E731
    lo, hi = (S * si) // sn, (S * (si + 1)) // sn
    prog_p = os.path.join(out, f"progress_shard{si}of{sn}.json")
    done = lo
    if os.path.exists(prog_p):
        with open(prog_p) as fh:
            done = max(lo, json.load(fh).get("done", lo))
        log(f"RESUMING shard at row {done} (block {lo}..{hi})")
    rep, qc, qr, nob = _files(out, S, N, k, H, "r+")
    t0 = time.time()
    B = a.anchors_per_batch
    for s0 in range(done, hi, B):
        idx = list(range(s0, min(s0 + B, hi)))
        cc = np.concatenate([context(cong, run_index, steps[i], a.L) for i in idx])
        cr = np.concatenate([context(red, run_index, steps[i], a.L) for i in idx])
        mean, last, q1, q2, nobs = fm_outputs(model, cc, cr, a.horizons, qidx, fp16)
        r = np.concatenate([proj(mean, "mean"), proj(last, "last")], 1)
        r[nobs == 0] = 0
        for j, i in enumerate(idx):
            sl = slice(j * N, (j + 1) * N)
            rep[i] = np.clip(r[sl], -60000, 60000).astype(np.float16)
            qc[i] = q1[sl].astype(np.float16); qr[i] = q2[sl].astype(np.float16)
            nob[i] = np.minimum(nobs[sl], 255).astype(np.uint8)
        if ((s0 - done) // B) % 50 == 0 or idx[-1] == hi - 1:
            for mm in (rep, qc, qr, nob):
                mm.flush()
            with open(prog_p, "w") as fh:
                json.dump({"done": idx[-1] + 1, "lo": lo, "hi": hi}, fh)
            el = time.time() - t0; rate = (idx[-1] + 1 - done) / max(el, 1e-6)
            log(f"  rows {idx[-1] + 1 - lo}/{hi - lo}  {el / 60:.1f} min  ETA {(hi - idx[-1] - 1) / max(rate, 1e-9) / 60:.1f} min"
                f"  ({rate * 2 * N:.0f} series/s, fp16 fallbacks {getattr(fm_outputs, 'n_fallback', 0)})")
    for mm in (rep, qc, qr, nob):
        mm.flush()
    with open(prog_p, "w") as fh:
        json.dump({"done": hi, "lo": lo, "hi": hi, "complete": True}, fh)
    log(f"shard {si}/{sn} complete (rows {lo}..{hi})")
    if a.stage == "all" and sn == 1:
        return _merge_single(out, S, N)
    return out


def _merge_single(out, S, N):
    with open(os.path.join(out, "progress.json"), "w") as fh:
        json.dump({"S": S, "N": N, "done": S, "complete": True}, fh)
    print(f"cache complete -> {out} ({sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e9:.2f} GB)")
    return out


if __name__ == "__main__":
    main()
