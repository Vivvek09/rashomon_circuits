"""Intervention transfer (RQ3, RQ5, cross-precision matrix).

A standardised intervention I = list of (layer, pos, feature, value) is built from the *BF16* graph and
applied unchanged to every variant through circuit-tracer's ``feature_intervention``:
  topK_ablate      top-K BF16 features by influence on the target logit, set to 0          (K in topk)
  topK_steer{s}    same features set to s * a_BF16                                         (s in steer_scales)
  randK_ablate     K features matched on |activation| to the top-K but outside them        (baseline)
  consK_ablate     top-K BF16 features that survive pruning in *every* main variant        (RQ5, stable)
  fragK_ablate     top-K BF16 features missing from >= 1 main variant graph                (RQ5, fragile)
  src:<v>          top-k features of variant v's own graph, ablated (cross-precision matrix)
For each we record the change in logit(y) and in logit(y) - logit(foil), and whether argmax flips.
Transfer ratio T_q = Delta_q / Delta_BF16 is computed in the analysis (plus sign agreement and
effect-size differences, which stay stable when Delta_BF16 is near 0).
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch

from .graphs import T_FEAT, dec_key


def _feat_tuples(keys, values):
    t, layer, pos, feat = dec_key(np.asarray(keys))
    return [(int(l), int(p), int(f), float(v)) for l, p, f, v in zip(layer, pos, feat, values)]


def build_interventions(cfg, base, presence: dict, cross: dict, pid: str) -> dict:
    """base: Summary of BF16 graph; presence: variant -> set(feature keys at default grid);
    cross: variant -> Summary (sources for the cross-precision matrix)."""
    keys, infl, act = base.feature_table()
    order = np.argsort(-infl, kind="stable")
    keys, infl, act = keys[order], infl[order], act[order]
    out = {}
    kmax = max(cfg["topk"])
    for k in cfg["topk"]:
        out[f"top{k}_ablate"] = _feat_tuples(keys[:k], np.zeros(min(k, len(keys))))
    ks = cfg["steer_k"]
    for s in cfg["steer_scales"]:
        out[f"top{ks}_steer{s:+g}"] = _feat_tuples(keys[:ks], s * act[:ks])
    # random features matched on |activation| (outside the top-kmax)
    rng = random.Random(f"{pid}-rand")
    pool = list(range(kmax, len(keys)))
    for k in cfg["topk"]:
        chosen = []
        avail = set(pool)
        for i in range(min(k, len(keys))):
            if not avail:
                break
            cand = sorted(avail, key=lambda j: abs(abs(act[j]) - abs(act[i])))[:5]
            j = rng.choice(cand)
            chosen.append(j)
            avail.discard(j)
        out[f"rand{k}_ablate"] = _feat_tuples(keys[chosen], np.zeros(len(chosen)))
    # consensus vs fragile (RQ5)
    gi = base.meta["default_grid"]
    base_pruned = set(base.feature_keys(gi).tolist())
    others = [v for v in presence if v != "base"]
    k = cfg["primary_k"]
    if others:
        cons = [kk for kk in keys if kk in base_pruned and all(kk in presence[v] for v in others)]
        frag = [kk for kk in keys if kk in base_pruned and any(kk not in presence[v] for v in others)]
        out[f"cons{k}_ablate"] = _feat_tuples(cons[:k], np.zeros(len(cons[:k])))
        out[f"frag{k}_ablate"] = _feat_tuples(frag[:k], np.zeros(len(frag[:k])))
    # cross-precision sources
    for v, sm in cross.items():
        kk, ii, _ = sm.feature_table()
        o = np.argsort(-ii, kind="stable")[:k]
        out[f"src:{v}"] = _feat_tuples(kk[o], np.zeros(len(o)))
    return {n: iv for n, iv in out.items() if len(iv) > 0}


@torch.no_grad()
def run_prompt(model, cfg, toks, target: int, foil: int, interventions: dict) -> list[dict]:
    logits, acts = model.get_activations(toks)                 # dense [n_layers, n_pos, d_tc]
    last = logits[0, -1].float()
    b_y, b_f = last[target].item(), last[foil].item()
    b_arg = int(last.argmax())
    rows = []
    for name, iv in interventions.items():
        ivs = [(l, p, f, v) for (l, p, f, v) in iv]
        here = torch.stack([acts[l, p, f].float() for (l, p, f, _) in ivs]) if ivs else torch.zeros(0)
        lg, _ = model.feature_intervention(toks, ivs, freeze_attention=cfg["freeze_attention"],
                                           return_activations=False)
        nl = lg[0, -1].float()
        i_y, i_f = nl[target].item(), nl[foil].item()
        rows.append(dict(
            intervention=name, n_feats=len(ivs), n_active_here=int((here > 0).sum().item()),
            act_sum_here=float(here.abs().sum().item()),
            base_logit_y=b_y, base_logit_foil=b_f, int_logit_y=i_y, int_logit_foil=i_f,
            dlogit_y=i_y - b_y, dld=(i_y - i_f) - (b_y - b_f),
            base_argmax=b_arg, int_argmax=int(nl.argmax()), flip=int(int(nl.argmax()) != b_arg),
            base_prob_y=float(torch.softmax(last, -1)[target]), int_prob_y=float(torch.softmax(nl, -1)[target]),
        ))
    del acts
    return rows


def save_rows(rows, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f)
    os.replace(tmp, path)
