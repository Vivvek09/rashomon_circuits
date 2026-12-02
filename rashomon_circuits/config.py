"""Presets, variant registry and paths.

Every run is fully described by one JSON-serialisable dict (``cfg``). The orchestrator writes it to
``<out>/config.json`` and every worker reads it back, so a run can be resumed or re-analysed exactly.
"""
from __future__ import annotations

import copy
import json
import os

# --------------------------------------------------------------------------------------------------
# Variant registry
# --------------------------------------------------------------------------------------------------
# role:
#   reference  - the BF16 model every comparison is made against (M_0)
#   main       - quantized deployment variants that define the empirical Rashomon set
#   fragile    - aggressive variants (3-bit); analysed on the prompts where they still agree
#   noise_n2   - numerical-precision floor (same weights, higher-precision forward pass)
#   noise_n3   - matched-norm perturbation floor (Gaussian / shuffled real rounding error)
#   ablation   - component / layer-band quantization (which part of the network drives divergence)
# kind: base | hiprec | rtn | nf4 | gptq | gauss | shuffle


def V(name, kind, role, label, bits=16, group=128, scope="all", layers=None, seed=0, ref=None):
    return dict(name=name, kind=kind, role=role, label=label, bits=bits, group=group, scope=scope,
                layers=layers, seed=seed, ref=ref)


def variant_registry(n_layers: int = 26) -> dict:
    q = n_layers // 4
    bands = [(0, q - 1), (q, 2 * q - 1), (2 * q, 3 * q - 1), (3 * q, n_layers - 1)]
    vs = [
        V("base", "base", "reference", "BF16", bits=16),
        V("fp32", "hiprec", "noise_n2", "FP32 (N2)", bits=32),
        V("int8_rtn", "rtn", "main", "INT8-RTN (per-ch)", bits=8, group=-1),
        V("int8_rtn_g128", "rtn", "main", "INT8-RTN g128", bits=8, group=128),
        V("int4_rtn", "rtn", "main", "INT4-RTN g128", bits=4, group=128),
        V("int4_rtn_pc", "rtn", "main", "INT4-RTN (per-ch)", bits=4, group=-1),
        V("int3_rtn", "rtn", "fragile", "INT3-RTN g128", bits=3, group=128),
        V("nf4", "nf4", "main", "NF4 (bnb, b64)", bits=4, group=64),
        V("gptq8", "gptq", "main", "GPTQ-8bit g128", bits=8, group=128),
        V("gptq4", "gptq", "main", "GPTQ-4bit g128", bits=4, group=128),
        V("gptq4_pc", "gptq", "main", "GPTQ-4bit (per-ch)", bits=4, group=-1),
        V("gptq3", "gptq", "fragile", "GPTQ-3bit g128", bits=3, group=128),
        # N3 matched-norm controls (reference perturbation = INT4-RTN g128 rounding error)
        V("gauss_s0", "gauss", "noise_n3", "Gauss-matched s0", bits=4, seed=0, ref="int4_rtn"),
        V("gauss_s1", "gauss", "noise_n3", "Gauss-matched s1", bits=4, seed=1, ref="int4_rtn"),
        V("gauss_s2", "gauss", "noise_n3", "Gauss-matched s2", bits=4, seed=2, ref="int4_rtn"),
        V("shuffle_s0", "shuffle", "noise_n3", "Shuffled-error s0", bits=4, seed=0, ref="int4_rtn"),
        V("shuffle_s1", "shuffle", "noise_n3", "Shuffled-error s1", bits=4, seed=1, ref="int4_rtn"),
        V("shuffle_s2", "shuffle", "noise_n3", "Shuffled-error s2", bits=4, seed=2, ref="int4_rtn"),
        # ablations: which component / layers drive divergence (INT4-RTN g128 applied partially)
        V("int4_attn_only", "rtn", "ablation", "INT4 attn-only", bits=4, scope="attn"),
        V("int4_mlp_only", "rtn", "ablation", "INT4 MLP-only", bits=4, scope="mlp"),
    ]
    for a, b in bands:
        vs.append(V(f"int4_L{a}-{b}", "rtn", "ablation", f"INT4 layers {a}-{b}", bits=4, layers=[a, b]))
    return {v["name"]: v for v in vs}


# --------------------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------------------
_COMMON = dict(
    model_name="google/gemma-2-2b",
    transcoder_set="gemma",            # = mwhanna/gemma-scope-transcoders (16k JumpReLU PLTs, frozen)
    n_layers=26,
    dtype="bfloat16",
    hiprec_dtype="float32",
    device="cuda",
    seed=0,
    # ---------------- prompts ----------------
    tasks=["twohop", "add", "antonym"],             # headline tasks (proposal #1)
    extra_tasks=[],                                 # e.g. ["singlehop", "ioi", "acronym"] (proposal #2)
    n_behavior_per_task=200,                        # prompts evaluated behaviourally
    n_agree_per_task=20,                            # agreeing prompts traced per task (main set)
    n_flip_total=30,                                # flip prompts traced for RQ4
    n_ablation_per_task=8,                          # agreeing prompts traced for ablation variants
    n_adapt_per_task=12,                            # agreeing prompts traced with adapted transcoders
    prefer_correct=True,
    min_agree_rate=0.5,                             # proposal: drop a variant (e.g. 3-bit) below this
    # ---------------- variants ----------------
    variants_main=["base", "fp32", "int8_rtn", "int4_rtn", "int3_rtn", "nf4", "gptq4", "gptq3",
                   "gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0"],
    # layer bands (int4_L*) are in the `full` preset; the course run spends that compute on the
    # adaptation control instead (it separates "the model changed" from "the transcoders stopped fitting")
    variants_ablation=["int4_attn_only", "int4_mlp_only"],
    flip_variants=["int8_rtn", "int4_rtn", "int3_rtn", "nf4", "gptq4", "gptq3"],
    adapt_variants=["base", "int4_rtn", "gptq4"],
    # ---------------- quantization ----------------
    nf4_blocksize=64,
    gptq_nsamples=64,
    gptq_seqlen=512,
    gptq_damp=0.01,
    gptq_act_order=False,
    gptq_blocksize=128,
    calib_dataset="wikitext",                       # wikitext-2-raw-v1 train; falls back to built-in text
    val_nseq=16,                                    # validation loss (Rashomon set definition)
    val_seqlen=512,
    # ---------------- attribution ----------------
    max_n_logits=1,                                 # single fixed target: BF16 top-1 token
    max_feature_nodes=4096,
    attr_batch_size=256,
    attr_batch_size_hiprec=32,
    offload=None,
    offload_hiprec="cpu",
    lazy_encoder=False,
    lazy_decoder=True,
    node_thresholds=[0.7, 0.8, 0.9],
    edge_thresholds=[0.95, 0.98],
    default_grid=[0.8, 0.98],
    export_examples=2,                              # prompts exported as circuit-tracer JSON (Fig. 1)
    # ---------------- interventions ----------------
    topk=[1, 3, 10],
    steer_scales=[-2.0, -1.0, 0.5, 2.0],
    steer_k=3,
    primary_k=3,
    freeze_attention=False,
    cross_variants=["base", "int8_rtn", "int4_rtn", "nf4", "gptq4"],
    intervention_variants=None,                     # None = all main variants; e.g. ["int4_rtn", "gptq4"]
    # ---------------- FVU / adaptation ----------------
    fvu_nseq=16,
    fvu_seqlen=128,
    adapt_nseq=96,
    adapt_seqlen=256,
    adapt_steps=300,
    adapt_batch_tokens=2048,
    adapt_lr=1e-4,
    adapt_sparsity_coef=0.05,
    # ---------------- kernel spot-check ----------------
    kernel_check=True,
    kernel_check_nprompts=60,
    # ---------------- statistics ----------------
    n_boot=10000,
    n_perm=10000,
    cv_folds=5,
    # ---------------- budget ----------------
    total_hours=11.0,
    reserve_hours_after_graphs=2.0,
    graph_rounds=3,                                 # prompt-major graph scheduling (see config.graph_round_ids)
)

PRESETS = {
    # CPU-only end-to-end test of the whole pipeline with GPT-2 + random JumpReLU transcoders
    "cpu_smoke": dict(
        model_name="gpt2", transcoder_set="random:512", n_layers=12, dtype="float32",
        hiprec_dtype="float64", device="cpu",
        tasks=["twohop", "add", "antonym"], extra_tasks=["singlehop", "ioi", "acronym"],
        n_behavior_per_task=6, n_agree_per_task=2, n_flip_total=3, n_ablation_per_task=1,
        n_adapt_per_task=1, min_agree_rate=0.0,
        variants_main=["base", "fp32", "int8_rtn", "int4_rtn", "nf4", "gptq4", "gptq3",
                       "gauss_s0", "shuffle_s0"],
        variants_ablation=["int4_attn_only", "int4_L0-2"],
        flip_variants=["int4_rtn", "gptq3"],
        cross_variants=["base", "int4_rtn", "gptq4"],
        gptq_nsamples=4, gptq_seqlen=64, calib_dataset="builtin", val_nseq=2, val_seqlen=64,
        max_feature_nodes=64, attr_batch_size=16, attr_batch_size_hiprec=16, offload_hiprec=None,
        export_examples=1, topk=[1, 3], steer_scales=[-1.0, 2.0],
        fvu_nseq=2, fvu_seqlen=32, adapt_nseq=4, adapt_seqlen=32, adapt_steps=3,
        adapt_batch_tokens=64, kernel_check=False, n_boot=200, n_perm=200, cv_folds=2,
        total_hours=1.0, reserve_hours_after_graphs=0.1, graph_rounds=2, adapt_variants=["base", "int4_rtn"],
    ),
    # Real Gemma-2-2B on Kaggle 2xT4, tiny sizes: checks every stage + benchmarks graph time (~25 min)
    "kaggle_smoke": dict(
        n_behavior_per_task=12, n_agree_per_task=2, n_flip_total=2, n_ablation_per_task=1,
        n_adapt_per_task=1, min_agree_rate=0.0,
        variants_ablation=["int4_attn_only", "int4_L0-5"],
        gptq_nsamples=8, gptq_seqlen=256, val_nseq=4, val_seqlen=256,
        max_feature_nodes=1024, export_examples=1, fvu_nseq=4, fvu_seqlen=64,
        adapt_nseq=8, adapt_seqlen=128, adapt_steps=5, adapt_batch_tokens=512,
        kernel_check_nprompts=12, n_boot=500, n_perm=500, cv_folds=2,
        total_hours=1.0, reserve_hours_after_graphs=0.25,
    ),
    # Course deliverable on Kaggle 2xT4 within one ~11 h session
    "course": dict(),
    # Proposal-scale study (A100/H100; multiple sessions via resume)
    "full": dict(
        extra_tasks=["singlehop", "ioi", "acronym"], n_behavior_per_task=400,
        n_agree_per_task=200, n_flip_total=200, n_ablation_per_task=40, n_adapt_per_task=40,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-5", "int4_L6-11",
                           "int4_L12-17", "int4_L18-25"],
        variants_main=["base", "fp32", "int8_rtn", "int8_rtn_g128", "int4_rtn", "int4_rtn_pc",
                       "int3_rtn", "nf4", "gptq8", "gptq4", "gptq4_pc", "gptq3",
                       "gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0", "shuffle_s1", "shuffle_s2"],
        flip_variants=["int8_rtn", "int4_rtn", "int4_rtn_pc", "int3_rtn", "nf4", "gptq4",
                       "gptq4_pc", "gptq3"],
        max_feature_nodes=8192, attr_batch_size=512, gptq_nsamples=128,
        adapt_nseq=256, adapt_steps=600, total_hours=200.0, reserve_hours_after_graphs=6.0, graph_rounds=10,
    ),
    # Extension: Llama-3.2-1B with ReLU per-layer transcoders
    "llama_course": dict(
        model_name="meta-llama/Llama-3.2-1B", transcoder_set="llama", n_layers=16,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-3", "int4_L4-7",
                           "int4_L8-11", "int4_L12-15"],
    ),
    # Generalization (proposal #2, Phase A): Qwen3-1.7B + circuit-tracer PLTs. UNTESTED: needs a
    # TransformerLens build that supports Qwen3 (circuit-tracer lists these transcoders as supported).
    "qwen3_course": dict(
        model_name="Qwen/Qwen3-1.7B", transcoder_set="mwhanna/qwen3-1.7b-transcoders-lowl0", n_layers=28,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-6", "int4_L7-13",
                           "int4_L14-20", "int4_L21-27"],
    ),
    # Extension: Gemma-2-2B with the 426K cross-layer transcoder (needs >=40 GB GPU)
    "clt_course": dict(transcoder_set="mntss/clt-gemma-2-2b-426k", adapt_variants=[]),
}


def make_config(preset: str = "course", overrides: dict | None = None) -> dict:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = copy.deepcopy(_COMMON)
    cfg.update(copy.deepcopy(PRESETS[preset]))
    if overrides:
        cfg.update(overrides)
    cfg["preset"] = preset
    reg = variant_registry(cfg["n_layers"])
    cfg["variants"] = reg
    for key in ("variants_main", "variants_ablation", "flip_variants", "adapt_variants", "cross_variants",
                "intervention_variants"):
        for v in cfg[key] or []:
            if v not in reg:
                raise KeyError(f"{key}: unknown variant {v!r}")
    # matched-noise references must be computable in the same worker (they are derived on the fly)
    return cfg


def save_config(cfg: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "config.json")
    with open(p, "w") as f:
        json.dump(cfg, f, indent=1)
    return p


def load_config(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "config.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------------------
# Graph scheduling (shared by run.py and worker.py)
# --------------------------------------------------------------------------------------------------
def graph_prompt_ids(s, cfg, v):
    ids = []
    if v in cfg["variants_main"]:
        ids += s["main"]
    if v == "base" or v in cfg["flip_variants"]:
        ids += s["flip"]
    if v == "base" or v in cfg["variants_ablation"]:
        ids += s["ablation"]
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def graph_round_ids(sel, cfg, v, r, R):
    """Prompt-major scheduling: round r (0..R-1) = r-th contiguous chunk of the main prompt list (tasks are
    interleaved, so every chunk is balanced); flip prompts go in the last round. If the deadline hits, every
    variant has graphs for the same leading prompts instead of some variants having none."""
    main = sel["main"]
    k = -(-len(main) // R) if main else 0
    chunk = set(main[r * k:(r + 1) * k])
    if r == R - 1:
        chunk |= set(sel["flip"])
    return [i for i in graph_prompt_ids(sel, cfg, v) if i in chunk]


# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------
def paths(out_dir: str) -> dict:
    p = dict(
        root=out_dir,
        prompts=os.path.join(out_dir, "prompts.jsonl"),
        behavior=os.path.join(out_dir, "behavior"),
        selection=os.path.join(out_dir, "selection.json"),
        graphs=os.path.join(out_dir, "graphs"),
        examples=os.path.join(out_dir, "graph_json"),
        interventions=os.path.join(out_dir, "interventions"),
        fvu=os.path.join(out_dir, "fvu"),
        adapt=os.path.join(out_dir, "adapt"),
        kernel=os.path.join(out_dir, "kernel_check"),
        logs=os.path.join(out_dir, "logs"),
        results=os.path.join(out_dir, "results"),
        figs=os.path.join(out_dir, "results", "figs"),
        tables=os.path.join(out_dir, "results", "tables"),
        timing=os.path.join(out_dir, "timing"),
    )
    for k, v in p.items():
        if k not in ("root", "prompts", "selection"):
            os.makedirs(v, exist_ok=True)
    return p


def cache_dir() -> str:
    d = os.environ.get("RC_CACHE", os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."),
                                                "rc_cache"))
    os.makedirs(d, exist_ok=True)
    return d
