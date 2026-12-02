"""Transcoder reconstruction quality per layer per variant (the transcoder-mismatch control).

FVU_l = ||y - y_hat||^2 / ||y - mean(y)||^2 where y = true MLP output and y_hat = frozen transcoder
reconstruction from the (possibly quantized) MLP input. A rise in FVU under quantization means the
frozen dictionary fits the quantized model less well; the matched-noise variants suffer the same misfit,
which is why they are the right control for graph differences.
"""
from __future__ import annotations

import numpy as np
import torch

from .quant import calibration_batches


def _is_plt(model):
    from circuit_tracer.transcoder import TranscoderSet
    return isinstance(model.transcoders, TranscoderSet)


@torch.no_grad()
def collect_io(model, toks_batch, layers, mb=4):
    """returns {layer: (x_in [T, d], y_out [T, d])} with BOS positions dropped (kept on GPU)."""
    in_names = {f"blocks.{l}.{model.feature_input_hook}": l for l in layers}
    out_names = {f"blocks.{l}.{model.original_feature_output_hook}": l for l in layers}
    xs = {l: [] for l in layers}
    ys = {l: [] for l in layers}
    stop = max(layers) + 1
    for i in range(0, toks_batch.shape[0], mb):
        t = toks_batch[i:i + mb].to(model.cfg.device)
        _, cache = model.run_with_cache(t, names_filter=lambda n: n in in_names or n in out_names,
                                        stop_at_layer=stop)
        for n, l in in_names.items():
            xs[l].append(cache[n][:, 1:].reshape(-1, cache[n].shape[-1]))
        for n, l in out_names.items():
            ys[l].append(cache[n][:, 1:].reshape(-1, cache[n].shape[-1]))
        del cache
    return {l: (torch.cat(xs[l]), torch.cat(ys[l])) for l in layers}


@torch.no_grad()
def layer_fvu(tc, x, y, chunk=1024):
    """FVU, L0, cosine and relative error for one per-layer transcoder."""
    sse = 0.0
    l0 = 0.0
    cos = 0.0
    y = y.float()
    mu = y.mean(0, keepdim=True)
    sst = (y - mu).pow(2).sum().item()
    ynorm2 = y.pow(2).sum().item()
    n = x.shape[0]
    for i in range(0, n, chunk):
        xb = x[i:i + chunk]
        f = tc.encode(xb)
        rec = tc.decode(f, xb).float()
        yb = y[i:i + chunk]
        sse += (yb - rec).pow(2).sum().item()
        l0 += (f > 0).float().sum().item()
        cos += torch.nn.functional.cosine_similarity(yb, rec, dim=-1).sum().item()
    return dict(fvu=sse / max(sst, 1e-12), l0=l0 / n, cos=cos / n, rel_err=(sse / max(ynorm2, 1e-12)) ** 0.5)


def compute_fvu(model, cfg, variant: str, log=print) -> list[dict]:
    if not _is_plt(model):
        log("[fvu] cross-layer transcoder: per-layer FVU skipped")
        return []
    calib = calibration_batches(model, cfg, cfg["fvu_nseq"], cfg["fvu_seqlen"], split="test", seed=cfg["seed"] + 7)
    rows = []
    L = model.cfg.n_layers
    chunk = 7
    for s in range(0, L, chunk):
        layers = list(range(s, min(L, s + chunk)))
        io = collect_io(model, calib, layers)
        for l in layers:
            x, y = io[l]
            r = layer_fvu(model.transcoders[l], x, y)
            r.update(variant=variant, layer=l, n_tokens=int(x.shape[0]))
            rows.append(r)
        del io
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log(f"[fvu] {variant}: mean FVU {np.mean([r['fvu'] for r in rows]):.4f}, "
        f"mean L0 {np.mean([r['l0'] for r in rows]):.1f}")
    return rows
