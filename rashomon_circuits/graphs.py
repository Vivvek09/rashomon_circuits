"""Attribution graphs -> compact keyed summaries.

circuit-tracer orders adjacency rows/cols as
    [selected features | error nodes (layer-major, n_layers*n_pos) | token nodes (n_pos) | logit nodes]
with rows = targets, cols = sources. Feature node i is active_features[selected_features[i]] =
(layer, pos, feature_id). Because the transcoder basis is frozen for every variant, the key
(layer, pos, feature_id) means the same thing in every graph, so graphs from different variants can
be compared node-by-node and edge-by-edge.

A summary stores every node (key, influence, activation) and the union of pruned edges over the
(tau_n, tau_e) grid with a bitmask saying at which grid points each edge/node survives.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

T_FEAT, T_ERR, T_TOK, T_LOGIT = 0, 1, 2, 3


def enc_key(t, layer, pos, feat):
    t = np.asarray(t, dtype=np.int64)
    return (((t * 64 + np.asarray(layer, np.int64)) * 1024 + np.asarray(pos, np.int64)) << 20) | np.asarray(feat, np.int64)


def dec_key(k):
    k = np.asarray(k, dtype=np.int64)
    feat = k & ((1 << 20) - 1)
    rest = k >> 20
    pos = rest % 1024
    rest = rest // 1024
    layer = rest % 64
    t = rest // 64
    return t, layer, pos, feat


def grid_points(cfg):
    return [(tn, te) for tn in cfg["node_thresholds"] for te in cfg["edge_thresholds"]]


def default_grid_index(cfg):
    return grid_points(cfg).index(tuple(cfg["default_grid"]))


def run_attribution(model, toks, target_id: int, cfg: dict, hiprec: bool = False):
    from circuit_tracer import attribute
    return attribute(
        toks, model,
        attribution_targets=torch.tensor([int(target_id)]),
        batch_size=cfg["attr_batch_size_hiprec"] if hiprec else cfg["attr_batch_size"],
        max_feature_nodes=cfg["max_feature_nodes"],
        offload=cfg["offload_hiprec"] if hiprec else cfg["offload"],
        verbose=False,
    )


@torch.no_grad()
def summarize(graph, cfg: dict, device=None) -> dict:
    from circuit_tracer.graph import (compute_edge_influence, compute_graph_scores,
                                      compute_node_influence, prune_graph)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    graph.to(device)
    A = graph.adjacency_matrix.float()
    graph.adjacency_matrix = A
    N = A.shape[0]
    n_pos = len(graph.input_tokens)
    n_layers = graph.cfg.n_layers
    n_logits = len(graph.logit_targets)
    sel = graph.selected_features.cpu()
    n_feat = len(sel)
    af = graph.active_features.cpu()[sel]
    acts_all = graph.activation_values.cpu()
    acts = acts_all[sel] if len(acts_all) == len(graph.active_features) else acts_all[:n_feat]

    # ----- node keys
    keys = np.zeros(N, dtype=np.int64)
    keys[:n_feat] = enc_key(T_FEAT, af[:, 0].numpy(), af[:, 1].numpy(), af[:, 2].numpy())
    e = np.arange(n_layers * n_pos)
    keys[n_feat:n_feat + n_layers * n_pos] = enc_key(T_ERR, e // n_pos, e % n_pos, 0)
    p = np.arange(n_pos)
    s = n_feat + n_layers * n_pos
    keys[s:s + n_pos] = enc_key(T_TOK, 0, p, 0)
    keys[s + n_pos:] = enc_key(T_LOGIT, n_layers, n_pos - 1, graph.logit_token_ids.cpu().numpy())

    # ----- influence on the target logit (full, unpruned graph)
    lw = torch.zeros(N, device=A.device)
    lw[-n_logits:] = graph.logit_probabilities.float()
    lw_n = lw / lw.sum().clamp(min=1e-12)
    infl = compute_node_influence(A, lw_n).float()
    feat_m = infl[:n_feat].sum().item()
    err_m = infl[n_feat:s].sum().item()
    tok_m = infl[s:s + n_pos].sum().item()
    tot = feat_m + err_m + tok_m
    try:
        rep, comp = compute_graph_scores(graph)
    except Exception:
        rep, comp = float("nan"), float("nan")

    # ----- pruning grid
    grids = grid_points(cfg)
    dgi = default_grid_index(cfg)
    lin_all, bit_all = [], []
    node_bits = torch.zeros(N, dtype=torch.int32, device=A.device)
    edge_score_default = None
    for gi, (tn, te) in enumerate(grids):
        pr = prune_graph(graph, node_threshold=tn, edge_threshold=te)
        node_bits |= pr.node_mask.int() << gi
        r, c = pr.edge_mask.nonzero(as_tuple=True)
        lin_all.append(r.long() * N + c.long())
        bit_all.append(torch.full_like(r, 1 << gi, dtype=torch.int32))
        if gi == dgi:
            pm = A.clone()
            pm[~pr.node_mask] = 0
            pm[:, ~pr.node_mask] = 0
            edge_score_default = compute_edge_influence(pm, lw_n)
    lin = torch.cat(lin_all)
    bits = torch.cat(bit_all)
    uniq, inv = torch.unique(lin, return_inverse=True)
    ebits = torch.zeros(len(uniq), dtype=torch.int32, device=A.device).scatter_add_(0, inv, bits)
    r = (uniq // N).long()
    c = (uniq % N).long()
    ew = A[r, c]
    es = edge_score_default[r, c] if edge_score_default is not None else torch.zeros_like(ew)

    meta = dict(
        n_nodes=int(N), n_feat=int(n_feat), n_pos=int(n_pos), n_layers=int(n_layers), n_logits=int(n_logits),
        n_active_total=int(len(graph.active_features)),
        target=int(graph.logit_token_ids[0].item()), target_prob=float(graph.logit_probabilities[0].item()),
        error_mass=err_m / max(tot, 1e-12), feature_mass=feat_m / max(tot, 1e-12), token_mass=tok_m / max(tot, 1e-12),
        replacement_score=float(rep), completeness_score=float(comp), grids=grids, default_grid=dgi,
        input_tokens=[int(t) for t in graph.input_tokens.cpu().tolist()],
        n_edges_default=int(((ebits >> dgi) & 1).sum().item()),
        n_nodes_default=int(((node_bits >> dgi) & 1).sum().item()),
    )
    return dict(
        keys=keys, infl=infl.cpu().numpy().astype(np.float32), act=acts.float().numpy().astype(np.float32),
        node_bits=node_bits.cpu().numpy().astype(np.int32),
        e_dst=r.cpu().numpy().astype(np.int32), e_src=c.cpu().numpy().astype(np.int32),
        e_w=ew.cpu().numpy().astype(np.float32), e_bits=ebits.cpu().numpy().astype(np.int32),
        e_score=es.float().cpu().numpy().astype(np.float32), meta=meta,
    )


def save_summary(summ: dict, path: str, extra_meta: dict | None = None):
    meta = dict(summ["meta"])
    if extra_meta:
        meta.update(extra_meta)
    arrs = {k: v for k, v in summ.items() if k != "meta"}
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, path)


class Summary:
    """Lazy view over a saved summary."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        for k in ("keys", "infl", "act", "node_bits", "e_dst", "e_src", "e_w", "e_bits", "e_score"):
            setattr(self, k, z[k])
        self.n_feat = self.meta["n_feat"]

    # nodes ------------------------------------------------------------
    def feature_keys(self, gi=None):
        k = self.keys[: self.n_feat]
        if gi is None:
            return k
        return k[((self.node_bits[: self.n_feat] >> gi) & 1).astype(bool)]

    def feature_table(self):
        """(keys, influence, activation) for all selected features."""
        return self.keys[: self.n_feat], self.infl[: self.n_feat], self.act[: self.n_feat]

    def nodes_at(self, gi):
        m = ((self.node_bits >> gi) & 1).astype(bool)
        return self.keys[m], self.infl[m]

    # edges ------------------------------------------------------------
    def edges_at(self, gi):
        m = ((self.e_bits >> gi) & 1).astype(bool)
        return self.keys[self.e_dst[m]], self.keys[self.e_src[m]], self.e_w[m], self.e_score[m]

    def top_edges(self, gi, k):
        d, s, w, sc = self.edges_at(gi)
        rank = sc if gi == self.meta["default_grid"] else np.abs(w)   # edge influence only stored at default
        o = np.argsort(-rank, kind="stable")[:k]
        return d[o], s[o], w[o], sc[o]


def export_example_json(graph, slug: str, out_dir: str, cfg: dict, log=print):
    """Neuronpedia/circuit-tracer frontend JSON (Figure 1 side-by-side graphs)."""
    try:
        from circuit_tracer.utils.create_graph_files import create_graph_files
        tn, te = cfg["default_grid"]
        create_graph_files(graph, slug=slug, output_path=out_dir, node_threshold=tn, edge_threshold=te)
        log(f"[export] wrote {slug} -> {out_dir}")
    except Exception as e:
        log(f"[export] skipped {slug}: {type(e).__name__}: {e}")


def trace_and_save(model, toks, target_id, cfg, path, extra_meta, hiprec=False, export=None, log=print):
    t0 = time.time()
    g = run_attribution(model, toks, target_id, cfg, hiprec=hiprec)
    t1 = time.time()
    summ = summarize(g, cfg)
    if export is not None:
        export_example_json(g, export[0], export[1], cfg, log=log)
    em = dict(extra_meta)
    em.update(attr_seconds=t1 - t0, summary_seconds=time.time() - t1)
    save_summary(summ, path, em)
    del g
    return summ["meta"], t1 - t0
