"""Real-kernel spot check (appendix; reviewer objection (b) "dequantized simulation != real kernels").

1. HF model in BF16 -> next-token log-probs (A).
2. Same HF model with every decoder-layer nn.Linear replaced by our simulated NF4 (quant.nf4) -> (B).
   Also checks, matrix by matrix, that quant.nf4 reproduces bitsandbytes' own dequantized weights.
3. HF model loaded with real bitsandbytes NF4 kernels (load_in_4bit) -> (C).
Reports top-1 agreement and KL for A-B, A-C, B-C, plus agreement between HF-sim and the
TransformerLens-sim behaviour (sanity check that both simulation paths agree).
"""
from __future__ import annotations

import gc
import json

import numpy as np
import torch

from . import quant


@torch.no_grad()
def _logprobs(model, tok, prompts, dev):
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(dev)
        out.append(torch.log_softmax(model(ids).logits[0, -1].float(), -1).cpu())
    return torch.stack(out)


def _kl(p_log, q_log):
    return (p_log.exp() * (p_log - q_log)).sum(-1)


def run(cfg, prompts, tl_nf4_top1: dict | None, log=print) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401
    except Exception as e:
        return dict(skipped=f"bitsandbytes unavailable: {e}")
    if not torch.cuda.is_available():
        return dict(skipped="no CUDA")
    dev = "cuda"
    texts = [p["prompt"] for p in prompts]
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    kw = dict(attn_implementation="eager") if "gemma" in cfg["model_name"] else {}
    m = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=torch.bfloat16, device_map=dev, **kw)
    m.eval()
    A = _logprobs(m, tok, texts, dev)
    # simulated NF4 on every Linear inside the decoder layers (lm_head / embeddings stay BF16)
    max_diff, frac_equal, n_mat = 0.0, [], 0
    for name, mod in m.model.layers.named_modules():
        if isinstance(mod, torch.nn.Linear):
            W = mod.weight.data
            sim = quant.nf4(W.float(), cfg.get("nf4_blocksize", 64))
            ref = quant.nf4_bnb(W.float(), cfg.get("nf4_blocksize", 64))
            if ref is not None:
                d = (sim.to(torch.bfloat16).float() - ref.to(torch.bfloat16).float()).abs()
                max_diff = max(max_diff, float(d.max()))
                frac_equal.append(float((d == 0).float().mean()))
            mod.weight.data.copy_(sim.to(W.dtype))
            n_mat += 1
    B = _logprobs(m, tok, texts, dev)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    m = AutoModelForCausalLM.from_pretrained(cfg["model_name"], quantization_config=bnb_cfg, device_map=dev, **kw)
    m.eval()
    C = _logprobs(m, tok, texts, dev)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    a1, b1, c1 = A.argmax(-1), B.argmax(-1), C.argmax(-1)
    res = dict(
        n_prompts=len(texts), n_matrices=n_mat,
        sim_vs_bnb_weights_max_abs_diff=max_diff,
        sim_vs_bnb_weights_frac_identical=float(np.mean(frac_equal)) if frac_equal else None,
        top1_agree_bf16_sim=float((a1 == b1).float().mean()), top1_agree_bf16_real=float((a1 == c1).float().mean()),
        top1_agree_sim_real=float((b1 == c1).float().mean()),
        kl_bf16_sim=float(_kl(A, B).mean()), kl_bf16_real=float(_kl(A, C).mean()), kl_real_sim=float(_kl(C, B).mean()),
    )
    if tl_nf4_top1:
        agree = [int(b1[i]) == tl_nf4_top1.get(p["id"], -1) for i, p in enumerate(prompts)]
        res["top1_agree_hf_sim_vs_tl_sim"] = float(np.mean(agree))
    log("[kernel] " + json.dumps(res))
    return res
