"""Model loading and variant switching.

One ReplacementModel (frozen transcoders) is loaded per worker. The BF16 reference weights of every
quantizable matrix are snapshotted to CPU once; switching to a variant = restore + quantize->dequantize
in place. GPTQ results are cached on disk so every stage (behaviour, graphs, interventions, FVU) sees
bit-identical weights.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time

import torch

from . import quant
from .config import cache_dir

DTYPES = {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
          "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16,
          "float64": torch.float64}


class FileLock:
    """Serialises heavy model loads across worker processes (avoids CPU-RAM spikes on Kaggle)."""

    def __init__(self, path, timeout=1200):
        self.path, self.timeout = path, timeout

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.time() - os.path.getmtime(self.path) > self.timeout or time.time() - t0 > self.timeout:
                    try:
                        os.remove(self.path)
                    except FileNotFoundError:
                        pass
                time.sleep(2)

    def __exit__(self, *a):
        os.close(self.fd)
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


def _random_transcoders(model_name: str, d_tc: int, device, dtype, seed: int = 0):
    """Random JumpReLU PLTs for CPU smoke tests (any TransformerLens model)."""
    from transformer_lens import HookedTransformerConfig  # noqa: F401
    from transformer_lens.loading_from_pretrained import get_pretrained_model_config
    from circuit_tracer.transcoder import TranscoderSet
    from circuit_tracer.transcoder.single_layer_transcoder import SingleLayerTranscoder
    from circuit_tracer.transcoder.activation_functions import JumpReLU

    c = get_pretrained_model_config(model_name)
    g = torch.Generator().manual_seed(seed)
    tcs = {}
    for layer in range(c.n_layers):
        thr = torch.full((d_tc,), 1.5)
        t = SingleLayerTranscoder(c.d_model, d_tc, JumpReLU(thr, 0.1), layer, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            t.W_enc.copy_(torch.randn(d_tc, c.d_model, generator=g) / c.d_model ** 0.5 * 1.2)
            t.b_enc.zero_()
            t.W_dec.copy_(torch.randn(d_tc, c.d_model, generator=g) * 0.05)
            t.b_dec.zero_()
        tcs[layer] = t.to(device, dtype)
    return TranscoderSet(tcs, feature_input_hook="ln2.hook_normalized",
                         feature_output_hook="hook_mlp_out", scan_name="random")


def load_model(cfg: dict, dtype_name: str | None = None, lazy_encoder=None, lazy_decoder=None,
               lock_dir: str | None = None, log=print):
    from circuit_tracer import ReplacementModel

    dtype = DTYPES[dtype_name or cfg["dtype"]]
    device = torch.device(cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu")
    le = cfg["lazy_encoder"] if lazy_encoder is None else lazy_encoder
    ld = cfg["lazy_decoder"] if lazy_decoder is None else lazy_decoder
    lock = FileLock(os.path.join(lock_dir, "model_load.lock")) if lock_dir else None
    t0 = time.time()
    if lock:
        lock.__enter__()
    try:
        ts = cfg["transcoder_set"]
        if ts.startswith("random:"):
            tcs = _random_transcoders(cfg["model_name"], int(ts.split(":")[1]), device, dtype, cfg["seed"])
            model = ReplacementModel.from_pretrained_and_transcoders(cfg["model_name"], tcs, device=device, dtype=dtype)
        else:
            model = ReplacementModel.from_pretrained(cfg["model_name"], ts, device=device, dtype=dtype,
                                                     lazy_encoder=le, lazy_decoder=ld)
        model.eval()
        gc.collect()
    finally:
        if lock:
            lock.__exit__()
    log(f"[load] {cfg['model_name']} + {cfg['transcoder_set']} dtype={dtype} lazy_enc={le} lazy_dec={ld} "
        f"in {time.time() - t0:.0f}s")
    check_dtype(model, dtype, log=log, out_dir=os.path.dirname(lock_dir) if lock_dir else None)
    return model


def check_dtype(model, dtype, log=print, out_dir=None):
    """The BF16 reference must really be BF16. On a T4 (sm_75, no native BF16) PyTorch emulates BF16 matmuls
    (slower, still BF16 rounding); a silent fallback to FP16/FP32 would change what 'BF16' and N2 mean."""
    seen = {}
    qp = quant.quantizable_params(model)
    for n, info in list(qp.items())[:4]:
        seen[n] = str(info["param"].dtype)
    seen["W_E"] = str(model.W_E.dtype)
    try:
        tc = model.transcoders[0] if hasattr(model.transcoders, "__getitem__") else None
        for k in ("W_enc", "W_dec"):
            t = getattr(tc, k, None) if tc is not None else None
            if t is not None:
                seen[f"transcoder0.{k}"] = str(t.dtype)
    except Exception:
        pass
    dev = str(next(model.parameters()).device)
    info = dict(requested=str(dtype), observed=seen, device=dev, cfg_dtype=str(model.cfg.dtype))
    if torch.cuda.is_available() and dev.startswith("cuda"):
        cc = torch.cuda.get_device_capability()
        info.update(gpu=torch.cuda.get_device_name(), compute_capability=f"{cc[0]}.{cc[1]}",
                    native_bf16=cc[0] >= 8)
        x = torch.randn(64, 64, device=dev, dtype=dtype)
        info["matmul_out_dtype"] = str((x @ x).dtype)
    bad = {k: v for k, v in seen.items() if not k.startswith("transcoder") and v != str(dtype)}
    log(f"[dtype] {json.dumps(info)}")
    if out_dir:
        try:
            with open(os.path.join(out_dir, "logs", f"dtype_check_{str(dtype).split('.')[-1]}.json"), "w") as f:
                json.dump(info, f, indent=1)
        except Exception:
            pass
    if bad:
        raise RuntimeError(f"model weights are not {dtype}: {bad}")
    if info.get("native_bf16") is False and dtype == torch.bfloat16:
        log("[dtype] NOTE: this GPU has no native BF16; matmuls are emulated (correct BF16 rounding, slower)")
    return info


def snapshot_weights(model) -> dict:
    return {n: info["param"].detach().to("cpu", copy=True) for n, info in quant.quantizable_params(model).items()}


def _gptq_cache_path(cfg, spec):
    key = json.dumps(dict(m=cfg["model_name"], d=cfg["dtype"], s=spec, n=cfg["gptq_nsamples"],
                          L=cfg["gptq_seqlen"], damp=cfg["gptq_damp"], ao=cfg["gptq_act_order"],
                          cal=cfg["calib_dataset"], seed=cfg["seed"]), sort_keys=True)
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), f"gptq_{spec['name']}_{h}.pt")


class VariantManager:
    def __init__(self, model, cfg, log=print):
        self.model, self.cfg, self.log = model, cfg, log
        self.snapshot = snapshot_weights(model)
        self.current = "base"

    @torch.no_grad()
    def restore(self):
        for n, info in quant.quantizable_params(self.model).items():
            info["param"].data.copy_(self.snapshot[n].to(info["param"].device))
        self.current = "base"

    @torch.no_grad()
    def set(self, name: str):
        if name == self.current:
            return
        spec = self.cfg["variants"][name]
        t0 = time.time()
        kind = spec["kind"]
        if kind in ("base", "hiprec"):
            self.restore()
        elif kind in ("rtn", "nf4", "gauss", "shuffle"):
            quant.apply_elementwise(self.model, spec, self.snapshot, self.cfg)
        elif kind == "gptq":
            path = _gptq_cache_path(self.cfg, spec)
            qp = quant.quantizable_params(self.model)
            if os.path.exists(path):
                sd = torch.load(path, map_location="cpu")
                for n, info in qp.items():
                    info["param"].data.copy_(sd[n].to(info["param"].device))
                self.log(f"[variant] {name}: loaded GPTQ weights from cache")
            else:
                quant.apply_gptq(self.model, spec, self.snapshot, self.cfg, log=self.log)
                sd = {n: info["param"].detach().cpu() for n, info in qp.items()}
                need = sum(t.numel() * t.element_size() for t in sd.values())
                if shutil.disk_usage(cache_dir()).free > 2 * need:
                    tmp = path + ".tmp"
                    torch.save(sd, tmp)
                    os.replace(tmp, path)
                del sd
        else:
            raise ValueError(kind)
        self.current = name
        if self.model.cfg.device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.log(f"[variant] -> {name} ({spec['label']}) in {time.time() - t0:.1f}s; "
                 f"rel. weight error {self.relative_error():.4f}")

    @torch.no_grad()
    def relative_error(self) -> float:
        num = den = 0.0
        for n, info in quant.quantizable_params(self.model).items():
            W0 = self.snapshot[n].to(info["param"].device).float()
            num += (info["param"].float() - W0).pow(2).sum().item()
            den += W0.pow(2).sum().item()
        return (num / max(den, 1e-30)) ** 0.5


# ------------------------------------------------------------------ helpers
def tokens(model, prompt: str) -> torch.Tensor:
    return model.ensure_tokenized(prompt)


@torch.no_grad()
def last_logits(model, toks: torch.Tensor) -> torch.Tensor:
    return model(toks.unsqueeze(0) if toks.ndim == 1 else toks)[0, -1].float()


def first_token_id(model, text: str):
    if text is None:
        return None
    ids = model.tokenizer(text, add_special_tokens=False).input_ids
    return int(ids[0]) if ids else None


def free(model):
    try:
        model.reset_hooks(including_permanent=True)
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
