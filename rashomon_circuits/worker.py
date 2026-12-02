"""Worker process: ``python -m rashomon_circuits.worker --out OUT --stage STAGE --jobs a,b,c [--deadline T]``

The orchestrator pins each worker to one GPU via CUDA_VISIBLE_DEVICES. Every unit of work writes its
own file, and existing files are skipped, so any stage can be killed and resumed.

Job names: a variant name (behavior / graphs / interventions), ``fvu:<v>``, ``adapt:<v>``, ``kernel``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import graphs as G  # noqa: E402
from . import interventions as I  # noqa: E402
from .config import graph_prompt_ids, graph_round_ids, load_config, paths  # noqa: E402
from .modeling import VariantManager, first_token_id, last_logits, load_model  # noqa: E402
from .prompts import load_prompts  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self, out, deadline):
        self.out = out
        self.cfg = load_config(out)
        self.P = paths(out)
        self.prompts = {p["id"]: p for p in load_prompts(self.P["prompts"])}
        self.deadline = deadline
        self.model = None
        self.vm = None
        self.model_kind = None
        self.sel = json.load(open(self.P["selection"])) if os.path.exists(self.P["selection"]) else None
        self.base_lp = None

    def time_left(self):
        return self.deadline - time.time() if self.deadline else float("inf")

    # ---------------------------------------------------------------- model management
    def ensure(self, kind="main"):
        """kind: main (cfg dtype, frozen transcoders) | hiprec | adapt (non-lazy decoders, discarded after)."""
        if self.model is not None and self.model_kind == kind and kind != "adapt":
            return
        self.release()
        if kind == "main":
            self.model = load_model(self.cfg, lock_dir=self.P["logs"], log=log)
        elif kind == "hiprec":
            from .modeling import DTYPES
            m = load_model(self.cfg, lazy_encoder=True, lock_dir=self.P["logs"], log=log)
            dt = DTYPES[self.cfg["hiprec_dtype"]]
            m.to(dt)
            m.cfg.dtype = dt
            from .modeling import check_dtype
            check_dtype(m, dt, log=log, out_dir=self.out)
            self.model = m
            log(f"[hiprec] up-cast to {dt}: same BF16 weights, higher-precision forward pass (N2)")
        elif kind == "adapt":
            self.model = load_model(self.cfg, lazy_encoder=False, lazy_decoder=False, lock_dir=self.P["logs"], log=log)
        self.model_kind = kind
        self.vm = VariantManager(self.model, self.cfg, log=log) if kind != "hiprec" else None
        if torch.cuda.is_available():
            log(f"[mem] GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    def release(self):
        if self.model is not None:
            try:
                self.model.reset_hooks(including_permanent=True)
            except Exception:
                pass
        self.model = None
        self.vm = None
        self.model_kind = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_variant(self, v):
        spec = self.cfg["variants"][v]
        if spec["kind"] == "hiprec":
            self.ensure("hiprec")
        else:
            if self.model_kind not in ("main", "adapt"):
                self.ensure("main")
            self.vm.set(v)


# ==================================================================== stages
@torch.no_grad()
def _base_logprobs(ctx: Ctx) -> dict:
    """BF16 last-position log-probs for every prompt (fp16, CPU), cached per worker. Needed for the
    KL(BF16 || variant) and logit-margin covariates: top-1 agreement alone hides large distribution shifts."""
    if getattr(ctx, "base_lp", None) is None:
        if ctx.model_kind not in ("main", "adapt"):
            ctx.ensure("main")
        prev = ctx.vm.current
        ctx.vm.restore()
        m = ctx.model
        ctx.base_lp = {pid: torch.log_softmax(last_logits(m, m.ensure_tokenized(p["prompt"])), -1).to("cpu", torch.float16)
                       for pid, p in ctx.prompts.items()}
        if prev != "base":
            ctx.vm.set(prev)
    return ctx.base_lp


@torch.no_grad()
def stage_behavior(ctx: Ctx, v: str):
    out = os.path.join(ctx.P["behavior"], f"{v}.json")
    if os.path.exists(out):
        log(f"[behavior] {v}: exists, skip")
        return
    base_lp = _base_logprobs(ctx)
    ctx.set_variant(v)
    m = ctx.model
    rows = []
    t0 = time.time()
    for pid, p in ctx.prompts.items():
        toks = m.ensure_tokenized(p["prompt"])
        lg = last_logits(m, toks)
        lp = torch.log_softmax(lg, -1)
        top = torch.topk(lp, 20)
        ans = first_token_id(m, p.get("answer"))
        b = base_lp[pid].to(lp.device, torch.float32)
        bt1, bt2 = torch.topk(b, 2).indices.tolist()
        kl = float((b.exp() * (b - lp)).sum().clamp(min=0))                   # KL(BF16 || variant), nats
        tv = float(0.5 * (b.exp() - lp.exp()).abs().sum())
        rows.append(dict(
            id=pid, top1=int(top.indices[0]), top2=int(top.indices[1]),
            top1_lp=float(top.values[0]), top2_lp=float(top.values[1]),
            ans_tok=ans, ans_lp=float(lp[ans]) if ans is not None else None,
            correct=int(ans is not None and int(top.indices[0]) == ans),
            entropy=float(-(lp.exp() * lp).sum()),
            margin=float(top.values[0] - top.values[1]),                         # own top-1 vs top-2 log-prob gap
            base_target_lp=float(lp[bt1]),                                        # log p(BF16 top-1) under variant
            base_margin=float(lp[bt1] - lp[bt2]),                                 # BF16 top-1 vs BF16 top-2, under variant
            kl_from_base=kl, tv_from_base=tv,
            top20=[int(i) for i in top.indices], top20_lp=[float(x) for x in top.values],
            top1_str=m.tokenizer.decode([int(top.indices[0])]), n_tok=int(len(toks)),
        ))
    # validation loss (defines the empirical Rashomon set R_eps)
    from .quant import calibration_batches
    val = calibration_batches(m, ctx.cfg, ctx.cfg["val_nseq"], ctx.cfg["val_seqlen"], split="test",
                              seed=ctx.cfg["seed"] + 3)
    losses = []
    mb = 1 if ctx.cfg["variants"][v]["kind"] == "hiprec" else 2      # fp32 logits over a 256k vocab are large
    for i in range(0, val.shape[0], mb):
        losses.append(float(m(val[i:i + mb].to(m.cfg.device), return_type="loss").float()))
    res = dict(variant=v, rows=rows, val_loss=float(np.mean(losses)), seconds=time.time() - t0,
               rel_weight_error=ctx.vm.relative_error() if ctx.vm else 0.0)
    json.dump(res, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    log(f"[behavior] {v}: {len(rows)} prompts, val loss {res['val_loss']:.4f}, "
        f"acc {np.mean([r['correct'] for r in rows]):.3f}, {time.time() - t0:.0f}s")


def stage_graphs(ctx: Ctx, v: str, suffix: str = "", ids=None, tag: str = ""):
    name = v + suffix
    d = os.path.join(ctx.P["graphs"], name)
    os.makedirs(d, exist_ok=True)
    ids = ids if ids is not None else graph_prompt_ids(ctx.sel, ctx.cfg, v)
    todo = [i for i in ids if not os.path.exists(os.path.join(d, f"{i}.npz"))]
    log(f"[graphs] {name}: {len(ids) - len(todo)}/{len(ids)} done, {len(todo)} to go")
    if not todo:
        return
    if not suffix:
        ctx.set_variant(v)
    hiprec = ctx.cfg["variants"][v]["kind"] == "hiprec"
    base_rows = ctx.sel["base_top"]
    times = []
    examples = set(ctx.sel.get("examples", []))
    export_variants = {"base", "int4_rtn", "nf4", "gptq4", "int8_rtn"}
    for n, pid in enumerate(todo):
        if ctx.time_left() < 60:
            log(f"[graphs] {name}: deadline reached after {n} prompts")
            break
        p = ctx.prompts[pid]
        toks = ctx.model.ensure_tokenized(p["prompt"])
        target = base_rows[pid]["top1"]
        export = (f"{pid}__{name}", ctx.P["examples"]) if (pid in examples and v in export_variants and not suffix) else None
        try:
            meta, secs = G.trace_and_save(ctx.model, toks, target, ctx.cfg, os.path.join(d, f"{pid}.npz"),
                                          dict(prompt_id=pid, variant=name, task=p["task"]), hiprec=hiprec,
                                          export=export, log=log)
        except torch.cuda.OutOfMemoryError:
            log(f"[graphs] {name}/{pid}: CUDA OOM -> retry with half batch + cpu offload")
            torch.cuda.empty_cache()
            c2 = dict(ctx.cfg)
            c2["attr_batch_size"] = max(16, ctx.cfg["attr_batch_size"] // 2)
            c2["attr_batch_size_hiprec"] = max(8, ctx.cfg["attr_batch_size_hiprec"] // 2)
            c2["offload"] = "cpu"
            meta, secs = G.trace_and_save(ctx.model, toks, target, c2, os.path.join(d, f"{pid}.npz"),
                                          dict(prompt_id=pid, variant=name, task=p["task"]), hiprec=hiprec, log=log)
        times.append(secs)
        if n < 3 or n % 10 == 0:
            log(f"[graphs] {name} {n + 1}/{len(todo)} {pid}: {secs:.1f}s, feat={meta['n_feat']}, "
                f"edges@default={meta['n_edges_default']}, err_mass={meta['error_mass']:.3f}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if times:
        tp = os.path.join(ctx.P["timing"], f"graphs_{name}{'_' + tag if tag else ''}.json")
        json.dump(dict(mean=float(np.mean(times)), n=len(times), times=times), open(tp, "w"))


def stage_interventions(ctx: Ctx, v: str):
    d = os.path.join(ctx.P["interventions"], v)
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    cfg = ctx.cfg
    ids = [i for i in ctx.sel["main"] if not os.path.exists(os.path.join(d, f"{i}.json"))]
    log(f"[interventions] {v}: {len(ctx.sel['main']) - len(ids)} done, {len(ids)} to go")
    if not ids:
        return
    ctx.set_variant(v)
    presence_vars = [x for x in cfg["variants_main"] if cfg["variants"][x]["role"] in ("reference", "main", "fragile")
                     and x not in ctx.sel.get("dropped", [])]
    t0 = time.time()
    for n, pid in enumerate(ids):
        if ctx.time_left() < 30:
            log("[interventions] deadline reached")
            break
        bp = os.path.join(gdir, "base", f"{pid}.npz")
        if not os.path.exists(bp):
            continue
        base = G.Summary(bp)
        gi = base.meta["default_grid"]
        presence, cross = {}, {}
        for x in presence_vars:
            f = os.path.join(gdir, x, f"{pid}.npz")
            if os.path.exists(f):
                sm = G.Summary(f) if x != "base" else base
                presence[x] = set(sm.feature_keys(gi).tolist())
                if x in cfg["cross_variants"]:
                    cross[x] = sm
        for x in cfg["cross_variants"]:
            if x not in cross:
                f = os.path.join(gdir, x, f"{pid}.npz")
                if os.path.exists(f):
                    cross[x] = G.Summary(f)
        ivs = I.build_interventions(cfg, base, presence, cross, pid)
        toks = torch.tensor(base.meta["input_tokens"], device=ctx.model.cfg.device)
        target = base.meta["target"]
        foil = ctx.sel["base_top"][pid]["top2"]
        rows = I.run_prompt(ctx.model, cfg, toks, target, foil, ivs)
        for r in rows:
            r.update(prompt_id=pid, variant=v, task=ctx.prompts[pid]["task"])
        I.save_rows(rows, os.path.join(d, f"{pid}.json"))
        if n < 2 or n % 10 == 0:
            log(f"[interventions] {v} {n + 1}/{len(ids)} {pid}: {len(rows)} interventions, "
                f"{(time.time() - t0) / (n + 1):.1f}s/prompt")


def stage_fvu(ctx: Ctx, v: str):
    from .fvu import compute_fvu
    out = os.path.join(ctx.P["fvu"], f"{v}.json")
    if os.path.exists(out):
        return
    ctx.set_variant(v)
    rows = compute_fvu(ctx.model, ctx.cfg, v, log=log)
    json.dump(rows, open(out, "w"))


def stage_adapt(ctx: Ctx, v: str):
    from .adapt import adapt_transcoders
    name = f"{v}+adapt"
    ids = ctx.sel["adapt"]
    d = os.path.join(ctx.P["graphs"], name)
    stats_p = os.path.join(ctx.P["adapt"], f"{v}.json")
    if os.path.exists(stats_p) and all(os.path.exists(os.path.join(d, f"{i}.npz")) for i in ids):
        log(f"[adapt] {v}: done, skip")
        return
    ctx.ensure("adapt")
    ctx.vm.set(v)
    rows = adapt_transcoders(ctx.model, ctx.cfg, v, log=log)
    json.dump(rows, open(stats_p, "w"))
    stage_graphs(ctx, v, suffix="+adapt", ids=ids)
    ctx.release()           # transcoders were modified: never reuse this model


def stage_kernel(ctx: Ctx):
    from .kernel_check import run
    out = os.path.join(ctx.P["kernel"], "result.json")
    if os.path.exists(out) or not ctx.cfg.get("kernel_check", True):
        return
    ctx.release()
    ids = list(ctx.prompts)[:: max(1, len(ctx.prompts) // ctx.cfg["kernel_check_nprompts"])][: ctx.cfg["kernel_check_nprompts"]]
    tl = None
    bp = os.path.join(ctx.P["behavior"], "nf4.json")
    if os.path.exists(bp):
        tl = {r["id"]: r["top1"] for r in json.load(open(bp))["rows"]}
    res = run(ctx.cfg, [ctx.prompts[i] for i in ids], tl, log=log)
    json.dump(res, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    ctx = Ctx(a.out, a.deadline)
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
    log(f"[worker] stage={a.stage} device={dev} jobs={a.jobs} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else '-'}")
    failures = 0
    for job in [j for j in a.jobs.split(",") if j]:
        if ctx.time_left() < 30:
            log(f"[worker] deadline reached; skipping {job}")
            continue
        t0 = time.time()
        try:
            if a.stage == "behavior":
                stage_behavior(ctx, job)
            elif a.stage == "graphs":
                v, _, rr = job.partition("#")          # "variant#round/R" (prompt-major) or plain "variant"
                if rr:
                    r, R = (int(x) for x in rr.split("/"))
                    stage_graphs(ctx, v, ids=graph_round_ids(ctx.sel, ctx.cfg, v, r, R), tag=f"r{r}")
                else:
                    stage_graphs(ctx, v)
            elif a.stage == "interventions":
                stage_interventions(ctx, job)
            elif a.stage == "controls":
                kind, _, v = job.partition(":")
                if kind == "fvu":
                    stage_fvu(ctx, v)
                elif kind == "adapt":
                    stage_adapt(ctx, v)
                elif kind == "kernel":
                    stage_kernel(ctx)
            else:
                raise ValueError(a.stage)
            log(f"[worker] {a.stage}:{job} finished in {time.time() - t0:.0f}s")
        except Exception:
            failures += 1
            log(f"[worker] {a.stage}:{job} FAILED\n{traceback.format_exc()}")
            ctx.release()
    log(f"[worker] done ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
