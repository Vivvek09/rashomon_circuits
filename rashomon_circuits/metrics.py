"""Graph distances and multiplicity metrics.

Distances between two summaries of the same prompt (same tokens -> same positions):
  J_E   edge Jaccard               |E_a & E_b| / |E_a | E_b|                     d_E = 1 - J_E
  J_V   feature-node Jaccard       over keyed (layer, pos, feature) nodes
  J_w   weighted edge Jaccard      sum min(|w_a|,|w_b|) / sum max(|w_a|,|w_b|)
  J_Vw  influence-weighted node Jaccard
  J_K   fixed-budget edge Jaccard  top-K edges by edge influence (controls for graph size)
  J_S   supernode edge Jaccard     features coarsened to (layer, feature_id), positions merged
Multiplicity (Marx, Calmon & Ustun 2020, adapted to mechanisms):
  ambiguity    alpha(delta) = 1/n sum_i 1[max_q d(G0(x_i), Gq(x_i)) > delta]
  discrepancy  Delta(delta) = max_q 1/n sum_i 1[d(G0(x_i), Gq(x_i)) > delta]
  explanation multiplicity M_{eps,tau} = 1/|S| sum_x 1[max_{i,j in R_eps} d(G_i, G_j) > tau]
  predictive ambiguity     A_eps = 1/N sum_i 1[exists c in R_eps: f_c(x_i) != f_0(x_i)]
"""
from __future__ import annotations

import numpy as np

from .graphs import T_FEAT, dec_key, enc_key

_EDGE_DT = np.dtype([("d", "<i8"), ("s", "<i8")])


def _edge_arr(d, s):
    a = np.empty(len(d), dtype=_EDGE_DT)
    a["d"], a["s"] = d, s
    return a


def _jaccards_from_weighted(ka, wa, kb, wb):
    """generic: ka/kb unique keys (any sortable dtype) with weights -> (J, J_weighted, n_a, n_b, n_inter)."""
    na, nb = len(ka), len(kb)
    if na == 0 and nb == 0:
        return 1.0, 1.0, 0, 0, 0
    allk = np.concatenate([ka, kb])
    u, inv = np.unique(allk, return_inverse=True)
    WA = np.zeros(len(u))
    WB = np.zeros(len(u))
    PA = np.zeros(len(u), bool)
    PB = np.zeros(len(u), bool)
    WA[inv[:na]] = np.abs(wa)
    WB[inv[na:]] = np.abs(wb)
    PA[inv[:na]] = True
    PB[inv[na:]] = True
    inter = int((PA & PB).sum())
    union = int((PA | PB).sum())
    J = inter / union if union else 1.0
    den = np.maximum(WA, WB).sum()
    Jw = float(np.minimum(WA, WB).sum() / den) if den > 0 else 1.0
    return J, Jw, na, nb, inter


def _coarsen(keys):
    t, layer, pos, feat = dec_key(keys)
    return np.where(t == T_FEAT, enc_key(t, layer, 0, feat), keys)


def _dedupe_edges(d, s, w):
    arr = _edge_arr(d, s)
    u, inv = np.unique(arr, return_inverse=True)
    W = np.zeros(len(u))
    np.add.at(W, inv, np.abs(w))
    return u, W


def compare(a, b, gi: int, budgets=(100, 500), gi_b: int | None = None) -> dict:
    """All distances between summaries a (at grid gi) and b (at grid gi_b, default gi); a = reference.
    gi_b != gi with b = a gives the CIRCUS-style re-pruning floor (N1)."""
    out = {}
    gb = gi if gi_b is None else gi_b
    da, sa, wa, _ = a.edges_at(gi)
    db, sb, wb, _ = b.edges_at(gb)
    J, Jw, na, nb, ni = _jaccards_from_weighted(_edge_arr(da, sa), wa, _edge_arr(db, sb), wb)
    out.update(J_E=J, J_w=Jw, n_edges_a=na, n_edges_b=nb, n_edges_inter=ni)
    # feature nodes
    ka, ia = a.nodes_at(gi)
    kb, ib = b.nodes_at(gb)
    fa = dec_key(ka)[0] == T_FEAT
    fb = dec_key(kb)[0] == T_FEAT
    Jv, Jvw, nfa, nfb, nfi = _jaccards_from_weighted(ka[fa], ia[fa], kb[fb], ib[fb])
    out.update(J_V=Jv, J_Vw=Jvw, n_feat_a=nfa, n_feat_b=nfb, n_feat_inter=nfi)
    # all nodes incl. error nodes
    Jall, _, _, _, _ = _jaccards_from_weighted(ka, ia, kb, ib)
    out["J_Vall"] = Jall
    # fixed edge budgets
    for K in budgets:
        d1, s1, w1, _ = a.top_edges(gi, K)
        d2, s2, w2, _ = b.top_edges(gb, K)
        out[f"J_K{K}"] = _jaccards_from_weighted(_edge_arr(d1, s1), w1, _edge_arr(d2, s2), w2)[0]
    # supernode level
    ua, WA = _dedupe_edges(_coarsen(da), _coarsen(sa), wa)
    ub, WB = _dedupe_edges(_coarsen(db), _coarsen(sb), wb)
    out["J_S"] = _jaccards_from_weighted(ua, WA, ub, WB)[0]
    # error mass
    out["err_a"] = a.meta["error_mass"]
    out["err_b"] = b.meta["error_mass"]
    out["d_err"] = b.meta["error_mass"] - a.meta["error_mass"]
    # replacement fidelity of each graph (how much of the target logit the features explain)
    out["rep_a"] = a.meta.get("replacement_score", float("nan"))
    out["rep_b"] = b.meta.get("replacement_score", float("nan"))
    out["comp_b"] = b.meta.get("completeness_score", float("nan"))
    for k in ("J_E", "J_V", "J_w", "J_Vw", "J_S", "J_Vall") + tuple(f"J_K{K}" for K in budgets):
        out["d" + k[1:]] = 1.0 - out[k]
    return out


def layer_edge_survival(a, b, gi: int, n_layers: int) -> np.ndarray:
    """fraction of reference edges (grouped by target-node layer) that survive in b. NaN = no edges."""
    da, sa, _, _ = a.edges_at(gi)
    db, sb, _, _ = b.edges_at(gi)
    ea = _edge_arr(da, sa)
    eb = _edge_arr(db, sb)
    present = np.isin(ea, eb)
    layer = dec_key(da)[1]
    out = np.full(n_layers + 1, np.nan)
    for l in range(n_layers + 1):
        m = layer == l
        if m.any():
            out[l] = present[m].mean()
    return out


def feature_presence(summ, gi):
    return set(summ.feature_keys(gi).tolist())


# ------------------------------------------------------------------ multiplicity
def ambiguity(dist: np.ndarray, delta: float) -> float:
    """dist: [n_prompts, n_variants] distances to the reference (NaN = missing)."""
    if dist.size == 0:
        return float("nan")
    mx = np.nanmax(np.where(np.isnan(dist), -np.inf, dist), axis=1)
    return float(np.mean(mx > delta))


def discrepancy(dist: np.ndarray, delta: float) -> float:
    if dist.size == 0:
        return float("nan")
    import warnings
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_q = np.nanmean(np.where(np.isnan(dist), np.nan, (dist > delta).astype(float)), axis=0)
    return float(np.nanmax(per_q))


def predictive_ambiguity(preds: np.ndarray, ref: np.ndarray) -> float:
    """preds: [n_prompts, n_configs] top-1 ids, ref: [n_prompts]"""
    if preds.size == 0:
        return float("nan")
    return float(np.mean((preds != ref[:, None]).any(axis=1)))


def explanation_multiplicity(pair_dist: np.ndarray, tau: float) -> float:
    """pair_dist: [n_prompts, n_pairs] pairwise graph distances inside the Rashomon set."""
    if pair_dist.size == 0:
        return float("nan")
    mx = np.nanmax(np.where(np.isnan(pair_dist), -np.inf, pair_dist), axis=1)
    return float(np.mean(mx > tau))
