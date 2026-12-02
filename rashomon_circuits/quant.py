"""Weight-only quantization, simulated as quantize -> dequantize on TransformerLens weights.

Why simulate: dequantized weights loaded into the BF16 ReplacementModel isolate weight rounding from
kernel numerics, and keep every circuit-tracer hook working unchanged (proposal sec. 5).

All quantizers act on the HuggingFace ``nn.Linear`` layout ``[out_features, in_features]`` so that
group size 128 / NF4 block 64 run along the input dimension exactly like GPTQModel / bitsandbytes.
TransformerLens stores weights differently, so we convert:

    W_Q, W_K, W_V   [h, d_model, d_head] -> [h*d_head, d_model]
    W_O             [h, d_head, d_model] -> [d_model, h*d_head]
    W_in, W_gate    [d_model, d_mlp]     -> [d_mlp, d_model]
    W_out           [d_mlp, d_model]     -> [d_model, d_mlp]

Embeddings / unembedding / norms / biases stay in BF16 (standard weight-only practice).
"""
from __future__ import annotations

import math
import re

import torch

_QPARAM = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\..*?(W_Q|_?W_K|_?W_V|W_O|W_in|W_gate|W_out)$")

_KIND_ID = {"W_Q": 1, "W_K": 2, "W_V": 3, "W_O": 4, "W_in": 5, "W_gate": 6, "W_out": 7}

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])


# ------------------------------------------------------------------ parameter discovery / layout
def quantizable_params(model) -> dict[str, dict]:
    """name -> {layer, component ('attn'|'mlp'), kind ('W_Q'...), param}"""
    out = {}
    for name, p in model.named_parameters():
        m = _QPARAM.match(name)
        if m and p.ndim in (2, 3):
            out[name] = dict(layer=int(m.group(1)), component=m.group(2), kind=m.group(3).lstrip("_"), param=p)
    return out


def to_linear(kind: str, W: torch.Tensor) -> torch.Tensor:
    if kind in ("W_Q", "W_K", "W_V"):
        h, dm, dh = W.shape
        return W.permute(0, 2, 1).reshape(h * dh, dm)
    if kind == "W_O":
        h, dh, dm = W.shape
        return W.permute(2, 0, 1).reshape(dm, h * dh)
    if kind in ("W_in", "W_gate", "W_out"):
        return W.t()
    raise ValueError(kind)


def from_linear(kind: str, L: torch.Tensor, shape) -> torch.Tensor:
    if kind in ("W_Q", "W_K", "W_V"):
        h, dm, dh = shape
        return L.reshape(h, dh, dm).permute(0, 2, 1).contiguous()
    if kind == "W_O":
        h, dh, dm = shape
        return L.reshape(dm, h, dh).permute(1, 2, 0).contiguous()
    if kind in ("W_in", "W_gate", "W_out"):
        return L.t().contiguous()
    raise ValueError(kind)


def in_scope(info: dict, spec: dict) -> bool:
    if spec.get("scope", "all") not in ("all", info["component"]):
        return False
    if spec.get("layers"):
        a, b = spec["layers"]
        if not (a <= info["layer"] <= b):
            return False
    return True


# ------------------------------------------------------------------ elementary quantizers ([out, in], fp32)
def _grid(bits: int):
    qmax = 2 ** (bits - 1) - 1
    return -qmax - 1, qmax


def quant_sym(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    lo, hi = _grid(bits)
    return torch.clamp(torch.round(x / scale), lo, hi) * scale


def sym_scale(x: torch.Tensor, bits: int) -> torch.Tensor:
    """symmetric absmax scale over the last dim (keepdim)."""
    _, hi = _grid(bits)
    return (x.abs().amax(dim=-1, keepdim=True) / hi).clamp(min=1e-10)


def rtn(L: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    """Round-to-nearest, symmetric, per-channel (group=-1) or grouped along the input dim."""
    out_f, in_f = L.shape
    if group is None or group <= 0 or group >= in_f:
        return quant_sym(L, sym_scale(L, bits), bits)
    pad = (-in_f) % group
    Lp = torch.nn.functional.pad(L, (0, pad)) if pad else L
    G = Lp.reshape(out_f, -1, group)
    Q = quant_sym(G, sym_scale(G, bits), bits).reshape(out_f, -1)
    return Q[:, :in_f]


def nf4(L: torch.Tensor, blocksize: int = 64) -> torch.Tensor:
    """bitsandbytes NF4 (no double quant): flatten row-major, absmax per block of 64, nearest code."""
    flat = L.reshape(-1)
    n = flat.numel()
    pad = (-n) % blocksize
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    B = flat.reshape(-1, blocksize)
    absmax = B.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    normed = B / absmax
    code = NF4_CODE.to(L.device, L.dtype)
    # nearest code via midpoints (exactly what bnb does with its decision tree)
    mids = (code[1:] + code[:-1]) / 2
    idx = torch.bucketize(normed, mids)
    deq = code[idx] * absmax
    return deq.reshape(-1)[:n].reshape(L.shape)


def nf4_bnb(L: torch.Tensor, blocksize: int = 64):
    """Reference path through bitsandbytes (CUDA only). Returns None when unavailable."""
    try:
        import bitsandbytes.functional as bnbf
    except Exception:
        return None
    if not L.is_cuda:
        return None
    w = L.to(torch.bfloat16).contiguous()
    q, state = bnbf.quantize_4bit(w, blocksize=blocksize, quant_type="nf4", compress_statistics=False)
    return bnbf.dequantize_4bit(q, state).to(L.dtype)


def gptq(L: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128, damp: float = 0.01,
         blocksize: int = 128, act_order: bool = False) -> torch.Tensor:
    """GPTQ (Frantar et al. 2022), symmetric grid identical to ``rtn`` so RTN vs GPTQ differ only in
    the error-compensating update. ``H`` = 2/N * sum x x^T of the layer input."""
    W = L.clone().float()
    H = H.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    d = damp * torch.mean(torch.diag(H))
    H += d * torch.eye(cols, device=H.device)
    for attempt in range(5):
        try:
            Hinv = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(Hinv)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except Exception:
            H += (10 ** attempt) * d * torch.eye(cols, device=H.device)
    else:
        return rtn(L, bits, group)
    Q = torch.zeros_like(W)
    per_channel = group is None or group <= 0 or group >= cols
    scale = sym_scale(W, bits) if per_channel else None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if not per_channel and col % group == 0:
                # group scale from the (already error-updated) weights of this group
                g_end = min(col + group, cols)
                cur = torch.cat([W1[:, i:min(i2 - i1, i + group)], W[:, i2:g_end]], dim=1) \
                    if g_end > i2 else W1[:, i:i + (g_end - col)]
                scale = sym_scale(cur, bits)
            w = W1[:, i]
            q = quant_sym(w.unsqueeze(1), scale, bits).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q


# ------------------------------------------------------------------ apply to a model
@torch.no_grad()
def apply_elementwise(model, spec: dict, snapshot: dict, cfg: dict):
    """RTN / NF4 / matched-noise variants. ``snapshot`` holds the BF16 reference weights (CPU)."""
    qp = quantizable_params(model)
    for name, info in qp.items():
        p = info["param"]
        W0 = snapshot[name].to(p.device)
        if not in_scope(info, spec):
            p.data.copy_(W0)
            continue
        L0 = to_linear(info["kind"], W0.float())
        kind = spec["kind"]
        if kind == "rtn":
            Lq = rtn(L0, spec["bits"], spec["group"])
        elif kind == "nf4":
            Lq = nf4(L0, cfg.get("nf4_blocksize", 64))
        elif kind in ("gauss", "shuffle"):
            ref = cfg["variants"][spec["ref"]]
            assert ref["kind"] == "rtn", "matched-noise reference must be an RTN variant"
            E = rtn(L0, ref["bits"], ref["group"]) - L0          # the real rounding error
            g = torch.Generator(device="cpu").manual_seed(1000 + 7919 * spec["seed"] + info["layer"] * 31
                                                          + _KIND_ID[info["kind"]])  # stable across processes
            if kind == "gauss":
                xi = torch.randn(E.shape, generator=g).to(E.device)
                xi = xi * (E.norm() / xi.norm().clamp(min=1e-12))   # ||xi||_F = ||W_q - W_0||_F
            else:
                perm = torch.randperm(E.numel(), generator=g).to(E.device)
                xi = E.reshape(-1)[perm].reshape(E.shape)          # same error values, random positions
            Lq = L0 + xi
        else:
            raise ValueError(kind)
        p.data.copy_(from_linear(info["kind"], Lq, W0.shape).to(p.dtype))


def calibration_batches(model, cfg: dict, nsamples: int, seqlen: int, split: str = "train", seed: int = 0):
    """Token batches [n, seqlen] from wikitext-2-raw-v1 (fallback: built-in text)."""
    text = None
    if cfg.get("calib_dataset", "wikitext") == "wikitext":
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
            text = "\n\n".join(t for t in ds["text"] if t.strip())
        except Exception as e:  # offline / no datasets
            print(f"[calib] wikitext unavailable ({type(e).__name__}); using built-in text", flush=True)
    if text is None:
        from . import prompts as P
        rng0 = __import__("random").Random(seed + (0 if split == "train" else 1))
        facts = [f"{c} is a city in {s}, whose capital is {P.STATE_CAPITAL[s]}." for c, s in P.US_CITY_STATE.items()]
        facts += [f"{c} is in {k}. The capital of {k} is {P.COUNTRY_CAPITAL.get(k, 'unknown')}."
                  for c, k in P.WORLD_CITY_COUNTRY.items()]
        facts += [f"{a} plus {b} equals {a + b}." for a in range(10, 60, 3) for b in range(11, 70, 7)]
        rng0.shuffle(facts)
        text = " ".join(facts * 20)
    ids = model.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    g = torch.Generator().manual_seed(seed + (0 if split == "train" else 12345))
    bos = model.tokenizer.bos_token_id
    batches = []
    for _ in range(nsamples):
        s = int(torch.randint(0, max(1, len(ids) - seqlen), (1,), generator=g))
        chunk = ids[s:s + seqlen - 1]
        if bos is not None:
            chunk = torch.cat([torch.tensor([bos]), chunk])
        batches.append(chunk)
    L = min(len(b) for b in batches)
    return torch.stack([b[:L] for b in batches])


@torch.no_grad()
def apply_gptq(model, spec: dict, snapshot: dict, cfg: dict, log=print):
    """Sequential GPTQ: layer l is calibrated on inputs produced by the already-quantized layers < l."""
    qp = quantizable_params(model)
    for name, info in qp.items():            # start from the reference weights
        info["param"].data.copy_(snapshot[name].to(info["param"].device))
    calib = calibration_batches(model, cfg, cfg["gptq_nsamples"], cfg["gptq_seqlen"], seed=cfg["seed"])
    dev = model.cfg.device
    n_layers = model.cfg.n_layers
    mb = max(1, 4096 // calib.shape[1])     # micro-batch rows
    by_layer: dict[int, dict] = {}
    for name, info in qp.items():
        by_layer.setdefault(info["layer"], {})[info["kind"]] = (name, info)
    for layer in range(n_layers):
        targets = {k: v for k, v in by_layer.get(layer, {}).items() if in_scope(v[1], spec)}
        if not targets:
            continue
        Hs = {"attn_in": None, "z": None, "mlp_in": None, "post": None}
        counts = {k: 0 for k in Hs}

        def acc(key, x):
            # [batch, pos, ...] -> [tokens, features]; hook_z is [b, pos, h, d_head] -> h-major flatten
            x = x.reshape(x.shape[0] * x.shape[1], -1).float()
            n = x.shape[0]
            if Hs[key] is None:
                Hs[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
            Hs[key] *= counts[key] / (counts[key] + n)
            counts[key] += n
            x = math.sqrt(2 / counts[key]) * x
            Hs[key] += x.t() @ x

        blk = model.blocks[layer]
        h1 = blk.attn.register_forward_pre_hook(lambda m, a, kw: acc("attn_in", kw["query_input"]), with_kwargs=True)
        fwd_hooks = [
            (f"blocks.{layer}.attn.hook_z", lambda t, hook: acc("z", t)),
            (f"blocks.{layer}.mlp.hook_in", lambda t, hook: acc("mlp_in", t)),
            (f"blocks.{layer}.mlp.old_mlp.hook_post", lambda t, hook: acc("post", t)),
        ]
        try:
            for i in range(0, calib.shape[0], mb):
                toks = calib[i:i + mb].to(dev)
                model.run_with_hooks(toks, fwd_hooks=fwd_hooks, stop_at_layer=layer + 1)
        finally:
            h1.remove()
        src = {"W_Q": "attn_in", "W_K": "attn_in", "W_V": "attn_in", "W_O": "z",
               "W_in": "mlp_in", "W_gate": "mlp_in", "W_out": "post"}
        for kind, (name, info) in targets.items():
            p = info["param"]
            L0 = to_linear(kind, p.data.float())
            Lq = gptq(L0, Hs[src[kind]], spec["bits"], spec["group"], damp=cfg["gptq_damp"],
                      blocksize=cfg["gptq_blocksize"], act_order=cfg["gptq_act_order"])
            p.data.copy_(from_linear(kind, Lq, p.shape).to(p.dtype))
        del Hs
        if layer % 5 == 0 or layer == n_layers - 1:
            log(f"[gptq {spec['name']}] layer {layer + 1}/{n_layers} done")
