"""Unit tests for the numerical core (CPU, no model downloads).   python -m pytest tests -q"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rashomon_circuits import metrics as M  # noqa: E402
from rashomon_circuits import quant as Q  # noqa: E402
from rashomon_circuits import stats as S  # noqa: E402
from rashomon_circuits.config import make_config, variant_registry  # noqa: E402
from rashomon_circuits.graphs import dec_key, enc_key  # noqa: E402
from rashomon_circuits.prompts import generate_prompts  # noqa: E402


def test_layout_roundtrip():
    for kind, shape in [("W_Q", (8, 64, 16)), ("W_K", (4, 64, 16)), ("W_O", (8, 16, 64)),
                        ("W_in", (64, 256)), ("W_gate", (64, 256)), ("W_out", (256, 64))]:
        W = torch.randn(shape)
        L = Q.to_linear(kind, W)
        assert torch.equal(Q.from_linear(kind, L, shape), W)
    # W_Q linear layout must equal HF q_proj: out index = h*d_head + d
    W = torch.randn(2, 5, 3)
    L = Q.to_linear("W_Q", W)
    assert torch.equal(L[1 * 3 + 2], W[1, :, 2])
    W = torch.randn(2, 3, 5)  # W_O [h, d_head, d_model]; HF o_proj in index = h*d_head + d
    L = Q.to_linear("W_O", W)
    assert torch.equal(L[:, 1 * 3 + 2], W[1, 2, :])


def test_rtn_grid():
    L = torch.randn(16, 256)
    for bits in (8, 4, 3):
        Lq = Q.rtn(L, bits, 128)
        G = Lq.reshape(16, 2, 128)
        for r in range(16):
            for g in range(2):
                assert len(torch.unique(G[r, g])) <= 2 ** bits
        err = (Lq - L).norm() / L.norm()
        assert err < {8: 0.01, 4: 0.15, 3: 0.3}[bits]
    assert (Q.rtn(L, 4, -1) - L).norm() > (Q.rtn(L, 4, 128) - L).norm()  # per-channel is coarser


def test_nf4():
    L = torch.randn(32, 128)
    Lq = Q.nf4(L, 64)
    B = Lq.reshape(-1, 64)
    for b in B:
        assert len(torch.unique(b)) <= 16
    assert (Lq - L).norm() / L.norm() < 0.15
    ref = Q.nf4_bnb(L.cuda()) if torch.cuda.is_available() else None
    if ref is not None:
        # bnb quantizes the bf16-rounded weight; values on a code midpoint may flip to the
        # neighbouring code, so compare on the same input and allow a tiny mismatch rate.
        mine = Q.nf4(L.to(torch.bfloat16).float(), 64).to(torch.bfloat16).float()
        mism = ((ref.cpu().float() - mine).abs() > 1e-2).float().mean().item()
        assert mism < 0.01, mism


def test_gptq_beats_rtn_on_output_error():
    torch.manual_seed(0)
    d_in, d_out, n = 128, 64, 2048
    X = torch.randn(n, d_in) @ torch.randn(d_in, d_in) * 0.3  # correlated inputs
    W = torch.randn(d_out, d_in)
    H = 2 * X.t() @ X / n
    for bits in (4, 3):
        Wr = Q.rtn(W, bits, 64)
        Wg = Q.gptq(W, H, bits, 64)
        er = ((X @ (Wr - W).t()) ** 2).mean()
        eg = ((X @ (Wg - W).t()) ** 2).mean()
        assert eg < er, (bits, eg, er)
        G = Wg.reshape(d_out, 2, 64)
        assert all(len(torch.unique(G[r, g])) <= 2 ** bits for r in range(d_out) for g in range(2))


def test_keys_roundtrip():
    k = enc_key([0, 1, 2, 3], [25, 3, 0, 26], [12, 0, 7, 11], [16383, 0, 0, 255999])
    t, l, p, f = dec_key(k)
    assert list(t) == [0, 1, 2, 3] and list(l) == [25, 3, 0, 26] and list(p) == [12, 0, 7, 11]
    assert list(f) == [16383, 0, 0, 255999]
    assert len(set(k.tolist())) == 4


def test_jaccard_and_multiplicity():
    a = (np.array([1, 2, 3]), np.array([10, 20, 30]))
    b = (np.array([1, 2, 4]), np.array([10, 20, 40]))
    J, Jw, na, nb, ni = M._jaccards_from_weighted(M._edge_arr(*a), np.ones(3), M._edge_arr(*b), np.array([1, 0.5, 1]))
    assert ni == 2 and abs(J - 0.5) < 1e-9 and abs(Jw - 1.5 / 4) < 1e-9
    dist = np.array([[0.1, 0.6], [0.2, 0.3], [0.7, 0.1]])
    assert M.ambiguity(dist, 0.5) == 2 / 3
    assert M.discrepancy(dist, 0.5) == 1 / 3
    assert M.predictive_ambiguity(np.array([[1, 1], [1, 2]]), np.array([1, 1])) == 0.5


def test_stats():
    rng = np.random.default_rng(0)
    a = rng.normal(1, 1, 200)
    b = rng.normal(0, 1, 200)
    _, p = S.perm_test_paired(a, b, 2000)
    assert p < 0.01
    h = S.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert abs(h["x"] - 0.03) < 1e-12 and abs(h["z"] - 0.06) < 1e-12 and abs(h["y"] - 0.06) < 1e-12
    pw = S.power_paired_proportions(200, 0.10, 0.30)
    assert 0.7 < pw < 0.95
    y = np.r_[np.zeros(50), np.ones(50)]
    X = (y + rng.normal(0, 0.5, 100))[:, None]
    r = S.grouped_cv_auroc(X, y, np.arange(100) % 20, 5)
    assert r["auroc"] > 0.8


def test_config_and_prompts():
    for preset in ("cpu_smoke", "kaggle_smoke", "course", "full", "llama_course", "qwen3_course", "clt_course"):
        cfg = make_config(preset)
        assert cfg["variants"]["base"]["role"] == "reference"
    assert "int4_L0-5" in variant_registry(26) and "int4_L18-25" in variant_registry(26)
    cfg = make_config("course")
    ps = generate_prompts(cfg)
    assert len({p["id"] for p in ps}) == len(ps)
    tasks = {p["task"] for p in ps}
    assert tasks == {"twohop", "add", "antonym"}
    assert all(p["answer"] for p in ps)
    langs = {p["lang"] for p in ps if p["task"] == "antonym"}
    assert langs == {"en", "fr", "zh"}


def test_prompt_major_scheduling():
    from rashomon_circuits.config import graph_round_ids
    from rashomon_circuits.run import assign_rounds
    cfg = make_config("course")
    sel = dict(main=[f"m{i}" for i in range(10)], flip=["f0", "f1"], ablation=["m0", "m1"])
    R = 3
    for v in ("base", "fp32", "int4_rtn", "int4_attn_only"):
        got = [i for r in range(R) for i in graph_round_ids(sel, cfg, v, r, R)]
        from rashomon_circuits.config import graph_prompt_ids
        assert sorted(got) == sorted(graph_prompt_ids(sel, cfg, v))      # rounds partition the work
    assert graph_round_ids(sel, cfg, "int4_rtn", 0, R) == ["m0", "m1", "m2", "m3"]
    assert "f0" in graph_round_ids(sel, cfg, "int4_rtn", R - 1, R)
    rounds = [[(f"{v}#{r}/{R}", 3.0 if v == "fp32" else 1.0) for v in ("base", "fp32", "int4_rtn", "nf4")] for r in range(R)]
    W = assign_rounds(rounds, 2, first={"fp32"})
    for w in W:                      # each worker: rounds in order; fp32 first inside its round
        rs = [int(j.split("#")[1].split("/")[0]) for j in w]
        assert rs == sorted(rs)
        for r in set(rs):
            js = [j for j in w if j.endswith(f"#{r}/{R}")]
            if any(j.startswith("fp32#") for j in js):
                assert js[0].startswith("fp32#")
    assert sorted(j for w in W for j in w) == sorted(n for jobs in rounds for n, _ in jobs)


def test_trend_and_adjusted_regression():
    import pandas as pd
    rng = np.random.default_rng(1)
    D = np.cumsum(rng.uniform(0.05, 0.2, size=(30, 3)), axis=1)       # increasing per prompt
    t = S.trend_test(D, ["a", "b", "c"], 2000)
    assert t["mean_tau"] > 0.9 and t["p"] < 0.01
    t2 = S.trend_test(D[:, ::-1], ["c", "b", "a"], 2000)
    assert t2["p"] > 0.5
    n = 200
    z = rng.normal(size=n)
    x = z + rng.normal(scale=0.3, size=n)
    y = 2 * z + rng.normal(scale=0.3, size=n)                          # y depends on x only through z
    df = pd.DataFrame(dict(y=y, x=x, z=z, g=np.arange(n) % 20))
    raw = S.mixed_effects(df, "y", "x", "g")
    adj = S.mixed_effects_adjusted(df, "y", "x", ["z"], "g")
    assert raw["p"] < 1e-6 and abs(adj["slope"]) < abs(raw["slope"]) / 3
