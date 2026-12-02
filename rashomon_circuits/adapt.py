"""Transcoder adaptation (Phase F of proposal #2; extension in proposal #1).

2x2 design:            original transcoder      adapted transcoder
   BF16 model          G(base)                  G(base+adapt)       <- control: adaptation alone
   INT4 model          G(int4_rtn)              G(int4_rtn+adapt)
Each adapted dictionary is initialised from the frozen Gemma Scope transcoder and fine-tuned on that
model's own MLP input/output pairs (threshold fixed; MSE + normalised L1). Because both start from the
same dictionary, feature i keeps its index unless it drifts. Drift is measured explicitly:
self-cosine of decoder rows, and for drifted features the best match among all original decoders
(one-to-many matches are counted, not forced to one-to-one).
"""
from __future__ import annotations

import numpy as np
import torch

from .fvu import _is_plt, collect_io, layer_fvu
from .quant import calibration_batches


def _jump(pre, thr):
    return pre * (pre > thr)


def finetune_layer(tc, x, y, cfg, seed=0):
    dev = x.device
    n = x.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_hold = max(1, n // 10)
    hold, train = perm[:n_hold].to(dev), perm[n_hold:].to(dev)
    before = layer_fvu(tc, x[hold], y[hold])
    W_enc = tc.W_enc.detach().float().clone().requires_grad_(True)
    b_enc = tc.b_enc.detach().float().clone().requires_grad_(True)
    W_dec = tc.W_dec.detach().float().clone().requires_grad_(True)
    b_dec = tc.b_dec.detach().float().clone().requires_grad_(True)
    W_dec0 = tc.W_dec.detach().float().clone()
    act_fn = tc.activation_function
    thr = act_fn.threshold.detach().float() if hasattr(act_fn, "threshold") else torch.zeros(1, device=dev)
    skip = tc.W_skip.detach().float() if getattr(tc, "W_skip", None) is not None else None
    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=cfg["adapt_lr"])
    yv = y[train].float()
    var = (yv - yv.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)
    l1_0 = None
    bt = cfg["adapt_batch_tokens"]
    xh, yh = x[hold].float(), y[hold].float()
    vh = (yh - yh.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)

    @torch.no_grad()
    def hold_fvu():
        f = _jump(xh @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec + (xh @ skip.t() if skip is not None else 0)
        return float((rec - yh).pow(2).sum(-1).mean() / vh)

    # early stop when held-out FVU has recovered (no >1% relative improvement over `adapt_patience` evals):
    # fewer steps = less feature drift, so feature i keeps meaning feature i
    every, patience = cfg.get("adapt_eval_every", 25), cfg.get("adapt_patience", 2)
    best, stall, steps_used = hold_fvu(), 0, cfg["adapt_steps"]
    for step in range(cfg["adapt_steps"]):
        if step and step % every == 0:
            cur = hold_fvu()
            if cur < best * 0.99:
                best, stall = cur, 0
            else:
                stall += 1
                if stall >= patience:
                    steps_used = step
                    break
        idx = train[torch.randint(0, len(train), (min(bt, len(train)),), generator=g).to(dev)]
        xb, yb = x[idx].float(), y[idx].float()
        f = _jump(xb @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec
        if skip is not None:
            rec = rec + xb @ skip.t()
        mse = (rec - yb).pow(2).sum(-1).mean() / var
        l1 = (f * W_dec.norm(dim=1)).sum(-1).mean()
        if l1_0 is None:
            l1_0 = l1.detach().clamp(min=1e-6)
        loss = mse + cfg["adapt_sparsity_coef"] * l1 / l1_0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tc.W_enc.data.copy_(W_enc.to(tc.W_enc.dtype))
        tc.b_enc.data.copy_(b_enc.to(tc.b_enc.dtype))
        tc.W_dec.data.copy_(W_dec.to(tc.W_dec.dtype))
        tc.b_dec.data.copy_(b_dec.to(tc.b_dec.dtype))
    after = layer_fvu(tc, x[hold], y[hold])
    align = alignment(W_dec0, tc.W_dec.detach().float())
    del W_enc, b_enc, W_dec, b_dec, opt
    return dict(fvu_before=before["fvu"], fvu_after=after["fvu"], l0_before=before["l0"], l0_after=after["l0"],
                steps_used=steps_used, **align)


@torch.no_grad()
def alignment(D0, D1, low=0.7, chunk=2048):
    n0 = D0 / D0.norm(dim=1, keepdim=True).clamp(min=1e-12)
    n1 = D1 / D1.norm(dim=1, keepdim=True).clamp(min=1e-12)
    self_cos = (n0 * n1).sum(1)
    drifted = torch.nonzero(self_cos < low).squeeze(1)
    best_not_self = 0
    hits = torch.zeros(D0.shape[0], dtype=torch.int32, device=D0.device)
    for i in range(0, len(drifted), chunk):
        ids = drifted[i:i + chunk]
        sims = n1[ids] @ n0.t()
        best = sims.argmax(1)
        best_not_self += int((best != ids).sum())
        hits.index_add_(0, best, torch.ones_like(best, dtype=torch.int32))
    return dict(self_cos_mean=float(self_cos.mean()), frac_cos_gt_0p9=float((self_cos > 0.9).float().mean()),
                frac_cos_gt_0p7=float((self_cos > 0.7).float().mean()), n_drifted=int(len(drifted)),
                n_drifted_best_match_other=best_not_self, n_one_to_many=int((hits > 1).sum()))


def adapt_transcoders(model, cfg, variant: str, log=print) -> list[dict]:
    if not _is_plt(model):
        log("[adapt] cross-layer transcoder: adaptation not implemented, skipped")
        return []
    calib = calibration_batches(model, cfg, cfg["adapt_nseq"], cfg["adapt_seqlen"], split="train",
                                seed=cfg["seed"] + 101)
    L = model.cfg.n_layers
    rows = []
    chunk = 4
    for s in range(0, L, chunk):
        layers = list(range(s, min(L, s + chunk)))
        io = collect_io(model, calib, layers)
        for l in layers:
            x, y = io[l]
            with torch.enable_grad():
                r = finetune_layer(model.transcoders[l], x, y, cfg, seed=cfg["seed"] + l)
            r.update(variant=variant, layer=l, n_tokens=int(x.shape[0]))
            rows.append(r)
            log(f"[adapt {variant}] L{l}: FVU {r['fvu_before']:.4f}->{r['fvu_after']:.4f} "
                f"L0 {r['l0_before']:.1f}->{r['l0_after']:.1f} selfcos {r['self_cos_mean']:.3f}")
        del io
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows
