# =====================================================================================================
#  RASHOMON CIRCUITS — complete project in ONE Kaggle cell  (GPU T4 x2, Internet ON, HF_TOKEN secret)
#  Same answer, different attribution graph under quantization (Gemma-2-2B + frozen Gemma Scope PLTs)
# =====================================================================================================
#  What this cell does, in order:
#    1. installs circuit-tracer 0.5.5 (+ bitsandbytes, statsmodels)      6. main run (both GPUs, resumable)
#    2. reads HF_TOKEN from Kaggle secrets                                7. prints report.md, shows figures
#    3. writes the rashomon_circuits package to /kaggle/working           8. zips everything for download
#    4. runs the unit tests
#    5. real-Gemma smoke run (all stages, tiny sizes) + timing benchmark -> auto-sizes the main run
#
#  GENERATED FILE: edit only the SETTINGS block below. The package source is embedded further down; to
#  change the code, edit rashomon_circuits/*.py in the repository and run `python build_kaggle_cell.py`.
# =====================================================================================================

# ----------------------------------------- SETTINGS (edit here) -------------------------------------
PRESET          = "course"        # "course" (one ~11h session) | "kaggle_smoke" (test only) | "full" |
                                  # "llama_course" | "qwen3_course" (untested) | "clt_course" (needs >=40 GB GPU)
RUN_SMOKE_FIRST = True            # strongly recommended: tests every stage on real Gemma first (~30 min)
SESSION_HOURS   = 11.5            # Kaggle GPU sessions stop at 12h; leave a margin for zipping
OUT             = "/kaggle/working/rc_out"
SMOKE_OUT       = "/kaggle/working/rc_smoke"
RESUME_FROM     = ""              # e.g. "/kaggle/input/my-rc-run/rc_out" to continue a previous session
OVERRIDES       = {}              # any config key, e.g. {"n_agree_per_task": 30, "max_feature_nodes": 8192}
AUTO_SCALE      = True            # shrink prompt counts if the benchmark says the run will not fit
# -----------------------------------------------------------------------------------------------------

import os, sys, subprocess, json, time, shutil, glob, textwrap
T0 = time.time()
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RC_CACHE"] = "/tmp/rc_cache"
SRC = "/kaggle/working/rashomon-circuits"

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r.returncode

def stream(cmd, cwd=SRC):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "oneDNN" in line or "optree" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
    return p.wait()

# ---------------------------------------------------------------- 1. install
sh(f"{sys.executable} -m pip install -q 'circuit-tracer==0.5.5' 'bitsandbytes>=0.45' statsmodels datasets pytest")

# ---------------------------------------------------------------- 2. HF token (Gemma-2 is gated)
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("Could not read the HF_TOKEN secret:", e)
assert os.environ.get("HF_TOKEN"), ("Add a Kaggle secret named HF_TOKEN (Add-ons -> Secrets) holding a Hugging Face "
                                   "token whose account has accepted the google/gemma-2-2b licence.")
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

# ---------------------------------------------------------------- 3. write the package
FILES = {
# ============================== rashomon_circuits/__init__.py ==============================
'rashomon_circuits/__init__.py': r'''"""Rashomon Circuits: quantized LLMs that agree on the answer can disagree on the mechanism.

Package layout
--------------
config.py        presets, variant registry, paths
prompts.py       six prompt families (two-hop, single-hop, addition, multilingual antonyms, IOI, acronyms)
quant.py         RTN / NF4 / GPTQ / matched-norm noise, applied as quantize->dequantize to TransformerLens weights
modeling.py      ReplacementModel loading, weight snapshot / variant switching, tokenisation helpers
graphs.py        attribution graphs -> compact, keyed summaries (nodes keyed by (layer, pos, feature))
metrics.py       edge / node / weighted Jaccard, error mass, multiplicity (ambiguity, discrepancy, M_eps_tau)
interventions.py BF16-derived ablation / steering transfer, random + consensus baselines, cross-precision matrix
fvu.py           transcoder reconstruction quality (FVU, L0) per layer per variant (mismatch control)
adapt.py         transcoder fine-tuning on quantized activations + feature alignment (Phase F)
kernel_check.py  real bitsandbytes NF4 kernel vs simulated NF4 spot-check (appendix)
stats.py         bootstrap, permutation tests, Holm, Spearman, mixed effects, grouped-CV AUROC, power
analysis.py      all tables, figures (F1-F8) and an auto-written report with hypothesis verdicts
worker.py        one process per GPU; runs one stage for a list of variants; resumable
run.py           orchestrator: stages, GPU assignment, deadlines, resume
"""

__version__ = "1.0.0"
''',
# ============================== rashomon_circuits/adapt.py ==============================
'rashomon_circuits/adapt.py': r'''"""Transcoder adaptation (Phase F of proposal #2; extension in proposal #1).

2x2 design:            original transcoder      adapted transcoder
   BF16 model          G(base)                  G(base+adapt)       <- control: adaptation alone
   INT4 model          G(int4_rtn)              G(int4_rtn+adapt)
Each adapted dictionary is initialised from the frozen Gemma Scope transcoder and fine-tuned on that
model's own MLP input/output pairs (threshold fixed; MSE + normalised L1). Because both start from the
same dictionary, feature i keeps its index unless it drifts. Drift is measured explicitly:
self-cosine of decoder rows, and for drifted features the best match among all original decoders
(one-to-many matches are counted, not forced to one-to-one).
"""
from __future__ import annotations

import numpy as np
import torch

from .fvu import _is_plt, collect_io, layer_fvu
from .quant import calibration_batches


def _jump(pre, thr):
    return pre * (pre > thr)


def finetune_layer(tc, x, y, cfg, seed=0):
    dev = x.device
    n = x.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_hold = max(1, n // 10)
    hold, train = perm[:n_hold].to(dev), perm[n_hold:].to(dev)
    before = layer_fvu(tc, x[hold], y[hold])
    W_enc = tc.W_enc.detach().float().clone().requires_grad_(True)
    b_enc = tc.b_enc.detach().float().clone().requires_grad_(True)
    W_dec = tc.W_dec.detach().float().clone().requires_grad_(True)
    b_dec = tc.b_dec.detach().float().clone().requires_grad_(True)
    W_dec0 = tc.W_dec.detach().float().clone()
    act_fn = tc.activation_function
    thr = act_fn.threshold.detach().float() if hasattr(act_fn, "threshold") else torch.zeros(1, device=dev)
    skip = tc.W_skip.detach().float() if getattr(tc, "W_skip", None) is not None else None
    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=cfg["adapt_lr"])
    yv = y[train].float()
    var = (yv - yv.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)
    l1_0 = None
    bt = cfg["adapt_batch_tokens"]
    xh, yh = x[hold].float(), y[hold].float()
    vh = (yh - yh.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)

    @torch.no_grad()
    def hold_fvu():
        f = _jump(xh @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec + (xh @ skip.t() if skip is not None else 0)
        return float((rec - yh).pow(2).sum(-1).mean() / vh)

    # early stop when held-out FVU has recovered (no >1% relative improvement over `adapt_patience` evals):
    # fewer steps = less feature drift, so feature i keeps meaning feature i
    every, patience = cfg.get("adapt_eval_every", 25), cfg.get("adapt_patience", 2)
    best, stall, steps_used = hold_fvu(), 0, cfg["adapt_steps"]
    for step in range(cfg["adapt_steps"]):
        if step and step % every == 0:
            cur = hold_fvu()
            if cur < best * 0.99:
                best, stall = cur, 0
            else:
                stall += 1
                if stall >= patience:
                    steps_used = step
                    break
        idx = train[torch.randint(0, len(train), (min(bt, len(train)),), generator=g).to(dev)]
        xb, yb = x[idx].float(), y[idx].float()
        f = _jump(xb @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec
        if skip is not None:
            rec = rec + xb @ skip.t()
        mse = (rec - yb).pow(2).sum(-1).mean() / var
        l1 = (f * W_dec.norm(dim=1)).sum(-1).mean()
        if l1_0 is None:
            l1_0 = l1.detach().clamp(min=1e-6)
        loss = mse + cfg["adapt_sparsity_coef"] * l1 / l1_0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tc.W_enc.data.copy_(W_enc.to(tc.W_enc.dtype))
        tc.b_enc.data.copy_(b_enc.to(tc.b_enc.dtype))
        tc.W_dec.data.copy_(W_dec.to(tc.W_dec.dtype))
        tc.b_dec.data.copy_(b_dec.to(tc.b_dec.dtype))
    after = layer_fvu(tc, x[hold], y[hold])
    align = alignment(W_dec0, tc.W_dec.detach().float())
    del W_enc, b_enc, W_dec, b_dec, opt
    return dict(fvu_before=before["fvu"], fvu_after=after["fvu"], l0_before=before["l0"], l0_after=after["l0"],
                steps_used=steps_used, **align)


@torch.no_grad()
def alignment(D0, D1, low=0.7, chunk=2048):
    n0 = D0 / D0.norm(dim=1, keepdim=True).clamp(min=1e-12)
    n1 = D1 / D1.norm(dim=1, keepdim=True).clamp(min=1e-12)
    self_cos = (n0 * n1).sum(1)
    drifted = torch.nonzero(self_cos < low).squeeze(1)
    best_not_self = 0
    hits = torch.zeros(D0.shape[0], dtype=torch.int32, device=D0.device)
    for i in range(0, len(drifted), chunk):
        ids = drifted[i:i + chunk]
        sims = n1[ids] @ n0.t()
        best = sims.argmax(1)
        best_not_self += int((best != ids).sum())
        hits.index_add_(0, best, torch.ones_like(best, dtype=torch.int32))
    return dict(self_cos_mean=float(self_cos.mean()), frac_cos_gt_0p9=float((self_cos > 0.9).float().mean()),
                frac_cos_gt_0p7=float((self_cos > 0.7).float().mean()), n_drifted=int(len(drifted)),
                n_drifted_best_match_other=best_not_self, n_one_to_many=int((hits > 1).sum()))


def adapt_transcoders(model, cfg, variant: str, log=print) -> list[dict]:
    if not _is_plt(model):
        log("[adapt] cross-layer transcoder: adaptation not implemented, skipped")
        return []
    calib = calibration_batches(model, cfg, cfg["adapt_nseq"], cfg["adapt_seqlen"], split="train",
                                seed=cfg["seed"] + 101)
    L = model.cfg.n_layers
    rows = []
    chunk = 4
    for s in range(0, L, chunk):
        layers = list(range(s, min(L, s + chunk)))
        io = collect_io(model, calib, layers)
        for l in layers:
            x, y = io[l]
            with torch.enable_grad():
                r = finetune_layer(model.transcoders[l], x, y, cfg, seed=cfg["seed"] + l)
            r.update(variant=variant, layer=l, n_tokens=int(x.shape[0]))
            rows.append(r)
            log(f"[adapt {variant}] L{l}: FVU {r['fvu_before']:.4f}->{r['fvu_after']:.4f} "
                f"L0 {r['l0_before']:.1f}->{r['l0_after']:.1f} selfcos {r['self_cos_mean']:.3f}")
        del io
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows
''',
# ============================== rashomon_circuits/analysis.py ==============================
'rashomon_circuits/analysis.py': r'''"""All analyses, tables, figures and the auto-written report.

    python -m rashomon_circuits.analysis --out OUT

Outputs in OUT/results/: summary.json, report.md, tables/*.csv|.tex, figs/*.png|.pdf, distances.csv,
interventions.csv. Each section is independent: a missing input produces a note, not a crash.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import traceback
from collections import defaultdict

import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as S
from .config import load_config, paths
from .graphs import Summary, dec_key, grid_points
from .prompts import load_prompts

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# colour-blind-safe palette (Okabe-Ito) + greys for controls
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10})


class A:
    def __init__(self, out):
        self.out = out
        self.cfg = load_config(out)
        self.P = paths(out)
        self.prompts = {p["id"]: p for p in load_prompts(self.P["prompts"])}
        self.sel = json.load(open(self.P["selection"]))
        self.V = self.cfg["variants"]
        self.dropped = set(self.sel.get("dropped", []))
        self.beh = {}
        for f in os.listdir(self.P["behavior"]):
            if f.endswith(".json"):
                d = json.load(open(os.path.join(self.P["behavior"], f)))
                self.beh[d["variant"]] = d
        self.top1 = {v: {r["id"]: r["top1"] for r in d["rows"]} for v, d in self.beh.items()}
        self.brow = {v: {r["id"]: r for r in d["rows"]} for v, d in self.beh.items()}
        self.fvu_v = self._load_fvu()
        self._cache = {}
        self._pair_memo = {}
        self.gi = grid_points(self.cfg).index(tuple(self.cfg["default_grid"]))
        self.grids = grid_points(self.cfg)
        self.summary = {}
        self.notes = []
        self.verdicts = []

    # -------------------------------------------------------------- io helpers
    def _load_fvu(self):
        rows = []
        if os.path.isdir(self.P["fvu"]):
            for f in os.listdir(self.P["fvu"]):
                if f.endswith(".json"):
                    rows += json.load(open(os.path.join(self.P["fvu"], f)))
        if not rows:
            return {}
        F = pd.DataFrame(rows)
        g = F.groupby("variant").fvu.mean()
        b = g.get("base", np.nan)
        return {v: dict(mean_fvu=float(x), d_fvu=float(x - b)) for v, x in g.items()}

    def cov(self, v, pid):
        """Behavioural covariates of (variant, prompt): KL(BF16||v), margins, FVU. NaN when unavailable."""
        r = self.brow.get(v, {}).get(pid, {})
        b = self.brow.get("base", {}).get(pid, {})
        nan = float("nan")
        out = dict(kl=r.get("kl_from_base", nan), tv=r.get("tv_from_base", nan),
                   bf16_margin=b.get("base_margin", nan),
                   q_margin=r.get("base_margin", nan))
        out["d_margin"] = out["q_margin"] - out["bf16_margin"] if out["q_margin"] == out["q_margin"] else nan
        f = self.fvu_v.get(v, {})
        out["d_fvu"] = f.get("d_fvu", nan)
        return out

    def S(self, v, pid):
        key = (v, pid)
        if key not in self._cache:
            p = os.path.join(self.P["graphs"], v, f"{pid}.npz")
            self._cache[key] = Summary(p) if os.path.exists(p) else None
            if len(self._cache) > 4000:
                self._cache.clear()
        return self._cache[key]

    def agrees(self, v, pid):
        t = self.top1.get(v, {})
        return pid in t and t[pid] == self.top1["base"][pid]

    def label(self, v):
        return self.V[v]["label"] if v in self.V else v

    def fig(self, name):
        for ext in ("png", "pdf"):
            plt.savefig(os.path.join(self.P["figs"], f"{name}.{ext}"))
        plt.close()

    def table(self, df, name, floatfmt="%.3f"):
        df.to_csv(os.path.join(self.P["tables"], f"{name}.csv"), index=False)
        try:
            with open(os.path.join(self.P["tables"], f"{name}.tex"), "w") as f:
                f.write(df.to_latex(index=False, float_format=lambda x: floatfmt % x, escape=True))
        except Exception:
            pass
        return df

    def quant_variants(self, roles=("main", "fragile")):
        return [v for v in self.cfg["variants_main"] if self.V[v]["role"] in roles and v not in self.dropped]

    def noise_variants(self, role):
        return [v for v in self.cfg["variants_main"] if self.V[v]["role"] == role]

    # -------------------------------------------------------------- distances
    def build_distances(self):
        rows = []
        main, flip, abl = self.sel["main"], self.sel["flip"], self.sel["ablation"]
        allv = list(dict.fromkeys(self.cfg["variants_main"] + self.cfg["variants_ablation"]))
        allv = [v for v in allv if v != "base"]
        for pid in list(dict.fromkeys(main + flip + abl)):
            b = self.S("base", pid)
            if b is None:
                continue
            setname = "main" if pid in main else ("flip" if pid in flip else "ablation")
            for v in allv:
                s = self.S(v, pid)
                if s is None:
                    continue
                grids = range(len(self.grids)) if setname == "main" else [self.gi]
                cv = self.cov(v, pid)
                for g in grids:
                    r = M.compare(b, s, g)
                    r.update(pid=pid, variant=v, grid=g, set=setname, task=self.prompts[pid]["task"],
                             agree=int(self.agrees(v, pid)), group=self.prompts[pid]["group"], **cv)
                    rows.append(r)
            # N1: re-pruning floor (reference at default grid vs reference at every other grid point)
            if setname == "main":
                for g in range(len(self.grids)):
                    if g == self.gi:
                        continue
                    r = M.compare(b, b, self.gi, gi_b=g)
                    r.update(pid=pid, variant=f"N1:{self.grids[g][0]}/{self.grids[g][1]}", grid=self.gi, set="main",
                             task=self.prompts[pid]["task"], agree=1, group=self.prompts[pid]["group"])
                    rows.append(r)
            # adapted transcoders (2x2 per adapted variant q): BF16|BF16+adapt, q|q+adapt, BF16+adapt|q+adapt
            for q in [x for x in self.cfg["adapt_variants"] if x != "base"]:
                for x, y, tag in (("base", "base+adapt", "base|base+adapt"), (q, f"{q}+adapt", f"{q}|{q}+adapt"),
                                  ("base+adapt", f"{q}+adapt", f"base+adapt|{q}+adapt")):
                    sx, sy = self.S(x, pid), self.S(y, pid)
                    if sx is not None and sy is not None:
                        r = M.compare(sx, sy, self.gi)
                        r.update(pid=pid, variant=f"ADAPT:{tag}", grid=self.gi, set="adapt", adapt_q=q,
                                 task=self.prompts[pid]["task"], agree=1, group=self.prompts[pid]["group"])
                        rows.append(r)
        # positive control: BF16 graphs of two DIFFERENT prompts of the same task (a genuinely different
        # circuit). Gives the distance scale an upper anchor: "d_E = 0.4" is read against this ceiling.
        by_task = defaultdict(list)
        for pid in main:
            if self.S("base", pid) is not None:
                by_task[self.prompts[pid]["task"]].append(pid)
        for task, lst in by_task.items():
            for i, j in zip(lst, lst[1:] + lst[:1]):
                if i == j:
                    continue
                r = M.compare(self.S("base", i), self.S("base", j), self.gi)
                r.update(pid=i, variant="POS:other-prompt", grid=self.gi, set="posctrl", task=task, agree=1,
                         group=self.prompts[i]["group"])
                rows.append(r)
        self.D = pd.DataFrame(rows)
        self.D.to_csv(os.path.join(self.P["results"], "distances.csv"), index=False)
        print(f"[analysis] {len(self.D)} graph comparisons", flush=True)

    def dmain(self, metric="d_E", agree_only=True):
        d = self.D[(self.D.set == "main") & (self.D.grid == self.gi)]
        if agree_only:
            d = d[d.agree == 1]
        return d.pivot_table(index="pid", columns="variant", values=metric, aggfunc="first")

    # -------------------------------------------------------------- floors / RQ1
    def floors(self, metric="d_E"):
        piv = self.dmain(metric)
        fl = {}
        n1 = [c for c in piv.columns if c.startswith("N1:")]
        if n1:
            fl["N1"] = piv[n1].values.ravel()
        n2 = [v for v in self.noise_variants("noise_n2") if v in piv]
        if n2:
            fl["N2"] = piv[n2].values.ravel()
        n3 = [v for v in self.noise_variants("noise_n3") if v in piv]
        if n3:
            fl["N3"] = piv[n3].values.ravel()
        fl = {k: v[~np.isnan(v)] for k, v in fl.items()}
        fl = {k: v for k, v in fl.items() if len(v)}
        d0 = {k: float(np.quantile(v, 0.95)) for k, v in fl.items()}
        # N3 (matched-norm perturbation) is primary: it asks whether the STRUCTURE of quantization error matters
        # beyond its size. N2 (compute precision) is a sanity check: almost any weight change beats it.
        primary = next((k for k in ("N3", "N2", "N1") if k in d0 and d0[k] > 0), next(iter(d0), None))
        return piv, fl, d0, primary

    def rq1(self):
        nb = self.cfg["n_boot"]
        piv, fl, d0, primary = self.floors()
        self.delta0, self.primary_floor, self.floor_dists = d0, primary, fl
        self.summary["delta0"] = d0
        self.summary["primary_floor"] = primary
        qv = [v for v in self.quant_variants() if v in piv]
        n3 = [v for v in self.noise_variants("noise_n3") if v in piv]
        n2 = [v for v in self.noise_variants("noise_n2") if v in piv]
        rows, pvals = [], {}
        dm = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.agree == 1)]
        pc = self.D[self.D.set == "posctrl"].d_E
        self.pos_ceiling = float(pc.median()) if len(pc) else float("nan")
        self.summary["positive_control_median_dE"] = self.pos_ceiling
        for v in qv + n3 + n2:
            x = piv[v].dropna()
            med = S.bootstrap_ci(x.values, np.median, nb)
            dv_ = dm[dm.variant == v]
            fl_ = self.fvu_v.get(v, {})
            r = dict(variant=v, label=self.label(v), role=self.V[v]["role"], n=len(x),
                     median_dE=med[0], lo=med[1], hi=med[2],
                     # covariates shown next to every divergence (council review): output shift and lens misfit
                     median_KL=float(dv_.kl.median()) if "kl" in dv_ else np.nan,
                     median_abs_d_margin=float(dv_.d_margin.abs().median()) if "d_margin" in dv_ else np.nan,
                     d_FVU=fl_.get("d_fvu", np.nan), median_replacement=float(dv_.rep_b.median()) if "rep_b" in dv_ else np.nan,
                     # Jaccard moves with graph size alone: show sizes and the weighted distance beside d_E
                     median_dw=float(dv_.d_w.median()) if len(dv_) else np.nan,
                     median_edges_ratio=float((dv_.n_edges_b / dv_.n_edges_a.replace(0, np.nan)).median()) if len(dv_) else np.nan,
                     median_feat_ratio=float((dv_.n_feat_b / dv_.n_feat_a.replace(0, np.nan)).median()) if len(dv_) else np.nan,
                     dE_over_pos_ceiling=med[0] / self.pos_ceiling if self.pos_ceiling == self.pos_ceiling and self.pos_ceiling > 0 else np.nan)
            for k, dv in d0.items():
                fr = S.bootstrap_ci((x.values > dv).astype(float), np.mean, nb)
                r[f"frac>d0({k})"], r[f"frac>d0({k})_lo"], r[f"frac>d0({k})_hi"] = fr
            if n3 and v in qv:
                ref = piv.loc[x.index, n3].mean(axis=1)
                diff, p = S.perm_test_paired(x.values, ref.values, self.cfg["n_perm"])
                r["d_minus_N3"], r["p_vs_N3"] = diff, p
                pvals[(v, "all")] = p
                for task in sorted({self.prompts[i]["task"] for i in x.index}):
                    ii = [i for i in x.index if self.prompts[i]["task"] == task]
                    _, pt = S.perm_test_paired(x.loc[ii].values, ref.loc[ii].values, self.cfg["n_perm"])
                    pvals[(v, task)] = pt
            if n2 and v in qv:
                ref2 = piv.loc[x.index, n2].mean(axis=1)
                r["d_minus_N2"], r["p_vs_N2"] = S.perm_test_paired(x.values, ref2.values, self.cfg["n_perm"])
            rows.append(r)
        hol = S.holm({f"{k[0]}|{k[1]}": p for k, p in pvals.items()})
        for r in rows:
            r["p_vs_N3_holm"] = hol.get(f"{r['variant']}|all", float("nan"))
        T = self.table(pd.DataFrame(rows), "rq1_distance_vs_floors")
        # low-margin prompts can give unstable graphs with no quantization at all: H1 by BF16-margin tercile
        if "bf16_margin" in dm and dm.bf16_margin.notna().any() and primary:
            mm = dm.drop_duplicates("pid").set_index("pid").bf16_margin.dropna()
            if mm.nunique() >= 3:
                terc = pd.qcut(mm.rank(method="first"), 3, labels=["low", "mid", "high"])
                tr = []
                for v in qv + n3 + n2:
                    x = piv[v].dropna()
                    for t in ("low", "mid", "high"):
                        ii = [i for i in x.index if terc.get(i) == t]
                        if ii:
                            tr.append(dict(variant=v, margin_tercile=t, n=len(ii), median_dE=float(x.loc[ii].median()),
                                           frac_gt_d0=float((x.loc[ii] > d0[primary]).mean()), floor=primary))
                self.table(pd.DataFrame(tr), "rq1_by_bf16_margin_tercile")
        ph = pd.DataFrame([dict(variant=k.split("|")[0], task=k.split("|")[1], p_holm=p) for k, p in hol.items()])
        self.table(ph, "rq1_perm_tests_holm")
        self.summary["rq1"] = rows
        # H1 verdict (INT4 / NF4)
        if primary:
            for v in [x for x in ("int4_rtn", "nf4") if x in qv]:
                fr = float((piv[v].dropna() > d0[primary]).mean())
                ok = fr >= 0.30
                others = "; ".join(f"{float((piv[v].dropna() > dv).mean()):.0%} > δ0({k})={dv:.3f}"
                                   for k, dv in d0.items() if k != primary)
                pv = next((r_.get("p_vs_N3_holm") for r_ in rows if r_["variant"] == v), float("nan"))
                self.verdicts.append(("H1", f"{self.label(v)}: {fr:.0%} of agreeing prompts exceed δ0({primary})="
                                      f"{d0[primary]:.3f} (threshold 30%); paired test vs N3 Holm p={pv:.3g}; "
                                      f"sanity floors: {others}; positive-control ceiling d_E={self.pos_ceiling:.3f}",
                                      "SUPPORTED" if ok else "REFUTED"))
            for v in [x for x in qv if self.V[x]["bits"] == 8]:
                inside = float((piv[v].dropna() > d0[primary]).mean()) < 0.30
                self.verdicts.append(("H1 (control)", f"{self.label(v)} inside floor (expected): "
                                      f"{'yes' if inside else 'no'}", "AS EXPECTED" if inside else "UNEXPECTED"))
        # F1: CDF with floor bands
        plt.figure(figsize=(6.2, 4))
        cols = {k: c for k, c in zip(("N1", "N2", "N3"), ("#bbbbbb", "#88ccee", "#ddcc77"))}
        for k, vals in fl.items():
            lo, hi = np.quantile(vals, [0.05, 0.95])
            plt.axvspan(lo, hi, color=cols[k], alpha=0.35, label=f"{k} floor (5-95%)")
        for i, v in enumerate(qv):
            x = np.sort(piv[v].dropna().values)
            if len(x):
                plt.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", color=PAL[i % len(PAL)],
                         lw=1.6, ls="--" if self.V[v]["role"] == "fragile" else "-", label=self.label(v))
        plt.xlabel("edge distance  d_E = 1 - Jaccard  (BF16 vs variant, agreeing prompts)")
        plt.ylabel("CDF over prompts")
        plt.title("F1  Graph distance vs noise floors")
        plt.legend(fontsize=7, frameon=False, loc="lower right")
        self.fig("F1_cdf_distance_floors")
        # all metrics robustness table (median per variant per metric)
        mets = ["d_E", "d_V", "d_w", "d_Vw", "d_S", "d_K100", "d_K500"]
        d = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.agree == 1)]
        rob = d.groupby("variant")[mets].median().reset_index()
        self.table(rob, "rq1_all_metrics_median")
        # per-grid sensitivity (distance at each threshold pair)
        dg = self.D[(self.D.set == "main") & (self.D.agree == 1) & (self.D.variant.isin(qv))]
        if len(dg):
            g = dg.groupby(["variant", "grid"]).d_E.median().unstack()
            g.columns = [f"tn={self.grids[c][0]},te={self.grids[c][1]}" for c in g.columns]
            self.table(g.reset_index(), "rq1_threshold_sensitivity")
        return T

    # -------------------------------------------------------------- multiplicity / RQ2
    def rq2(self):
        nb = self.cfg["n_boot"]
        piv, fl, d0, primary = self.floors()
        main_q = [v for v in self.quant_variants(("main",)) if v in piv]
        frag = [v for v in self.quant_variants(("fragile",)) if v in piv]
        rows = []
        tasks = sorted({self.prompts[i]["task"] for i in piv.index})
        for task in tasks + ["ALL"]:
            idx = [i for i in piv.index if task == "ALL" or self.prompts[i]["task"] == task]
            for setname, Q in (("main", main_q), ("main+fragile", main_q + frag)):
                if not Q:
                    continue
                X = piv.loc[idx, Q].values
                for k, dv in d0.items():
                    a = S.bootstrap_fn_ci(len(idx), lambda ii: M.ambiguity(X[ii], dv), nb)
                    dd = S.bootstrap_fn_ci(len(idx), lambda ii: M.discrepancy(X[ii], dv), nb)
                    rows.append(dict(task=task, set=setname, floor=k, delta0=dv, n=len(idx),
                                     ambiguity=a[0], amb_lo=a[1], amb_hi=a[2],
                                     discrepancy=dd[0], disc_lo=dd[1], disc_hi=dd[2]))
        T1 = self.table(pd.DataFrame(rows), "T1_ambiguity_discrepancy")
        self.summary["T1"] = rows
        # F2: alpha(delta) curves per bit-width
        bits_groups = defaultdict(list)
        for v in main_q + frag:
            bits_groups[self.V[v]["bits"]].append(v)
        xs = np.linspace(0, 1, 101)
        plt.figure(figsize=(6, 3.8))
        for i, (b, vs) in enumerate(sorted(bits_groups.items(), reverse=True)):
            X = piv[vs].values
            plt.plot(xs, [M.ambiguity(X, x) for x in xs], color=PAL[i], lw=1.8, label=f"{b}-bit ({', '.join(self.label(v) for v in vs)})")
        for k, dv in d0.items():
            plt.axvline(dv, color="grey", ls=":", lw=1)
            plt.text(dv, 1.01, f"δ0({k})", fontsize=7, rotation=90, va="bottom", ha="center")
        plt.xlabel("tolerance δ (edge distance)")
        plt.ylabel("circuit ambiguity α(δ)")
        plt.title("F2  Ambiguity vs tolerance by bit-width")
        plt.legend(fontsize=7, frameon=False)
        self.fig("F2_ambiguity_vs_delta")
        # H2: monotone in bits, GPTQ < RTN at equal bits. Computed on the COMMON-agreement set (prompts on which
        # every compared variant agrees with BF16): per-variant agreement filtering would compare INT3 on a
        # smaller, easier prompt subset than INT8 (survivorship bias).
        common_main = piv[main_q].dropna().index
        common = piv[main_q + frag].dropna().index
        h2_set = "main+fragile"
        if frag and (len(common) < 5 or len(common) < 0.7 * len(common_main)):
            # 3-bit variants would remove >30% of prompts: keep them out of the common set, report separately
            fr_rows = [dict(variant=v, n_own_agree=int(piv[v].notna().sum()),
                            median_dE_own_agree=float(piv[v].median())) for v in frag]
            self.table(pd.DataFrame(fr_rows), "rq2_fragile_separate")
            common, h2_set = common_main, (f"main only: 3-bit variants would cut the set from {len(common_main)} "
                                           f"to {len(common)} prompts; reported separately in rq2_fragile_separate")
            frag = []
        self.notes.append(f"H2 uses the common-agreement set: n={len(common)} prompts ({h2_set}).")
        piv = piv.loc[common]
        med = {v: float(np.nanmedian(piv[v])) if len(piv) else float("nan") for v in main_q + frag}
        fam = defaultdict(list)
        for v in main_q + frag:
            sp = self.V[v]
            if sp["kind"] in ("rtn", "gptq") and (sp["group"] == 128 or sp["bits"] == 8):
                fam[sp["kind"]].append((sp["bits"], med[v], v))
        mono = {}
        for k, lst in fam.items():
            lst.sort(key=lambda t: -t[0])
            meds = [m for _, m, _ in lst]
            mono[k] = dict(order=[(b, round(m, 4)) for b, m, _ in lst], monotone=bool(all(np.diff(meds) >= -1e-9)) if len(meds) > 1 else None)
        tests = []
        for b in (4, 3, 8):
            r_ = [v for v in main_q + frag if self.V[v]["kind"] == "rtn" and self.V[v]["bits"] == b and self.V[v]["group"] in (128, -1)]
            g_ = [v for v in main_q + frag if self.V[v]["kind"] == "gptq" and self.V[v]["bits"] == b and self.V[v]["group"] in (128, -1)]
            for rv in r_:
                for gv in g_:
                    if self.V[rv]["group"] != self.V[gv]["group"] and b != 8:
                        continue
                    ii = piv[[rv, gv]].dropna().index
                    diff, p = S.perm_test_paired(piv.loc[ii, gv].values, piv.loc[ii, rv].values, self.cfg["n_perm"], alternative="less")
                    tests.append(dict(bits=b, gptq=gv, rtn=rv, n=len(ii), median_gptq=float(piv.loc[ii, gv].median()),
                                      median_rtn=float(piv.loc[ii, rv].median()), mean_diff=diff, p_gptq_less=p))
            n_ = [v for v in main_q if self.V[v]["kind"] == "nf4" and self.V[v]["bits"] == b]
            for nv in n_:
                for rv in r_:
                    ii = piv[[rv, nv]].dropna().index
                    diff, p = S.perm_test_paired(piv.loc[ii, nv].values, piv.loc[ii, rv].values, self.cfg["n_perm"], alternative="two-sided")
                    tests.append(dict(bits=b, gptq=nv, rtn=rv, n=len(ii), median_gptq=float(piv.loc[ii, nv].median()),
                                      median_rtn=float(piv.loc[ii, rv].median()), mean_diff=diff, p_gptq_less=p))
        self.table(pd.DataFrame(tests), "rq2_quantizer_tests")
        # formal paired trend test (Kendall tau per prompt, bits descending, sign-flip permutation)
        trends = {}
        for k, lst in fam.items():
            if len(lst) > 1:
                order = [v for _, _, v in lst]
                trends[k] = S.trend_test(piv[order].values, order, self.cfg["n_perm"])
        if trends:
            self.table(pd.DataFrame([dict(family=k, **t) for k, t in trends.items()]), "rq2_trend_tests")
        self.summary["rq2"] = dict(medians=med, monotone=mono, tests=tests, trend=trends, n_common=len(common))
        all_mono = all(m["monotone"] for m in mono.values() if m["monotone"] is not None) if mono else None
        if trends:
            self.verdicts.append(("H2 (trend test)", "; ".join(
                f"{k}: mean Kendall τ={t['mean_tau']:.2f} (n={t['n']}, p={t['p']:.3g})" for k, t in trends.items()),
                "SUPPORTED" if all(t["p"] < 0.05 and t["mean_tau"] > 0 for t in trends.values()) else "NOT SUPPORTED"))
        g_less = [t for t in tests if "gptq" in t["gptq"] and t["bits"] in (4, 3)]
        g_ok = bool(g_less) and all(t["median_gptq"] <= t["median_rtn"] for t in g_less)
        g_sig = bool(g_less) and any(t["p_gptq_less"] < 0.05 for t in g_less)
        if all_mono is not None:
            self.verdicts.append(("H2", f"monotone medians in bits within families (n={len(common)} common prompts): {mono}",
                                  "SUPPORTED" if all_mono else "REFUTED"))
        if g_less:
            self.verdicts.append(("H2", "GPTQ < RTN at equal bits: " + "; ".join(
                f"{t['bits']}b {t['median_gptq']:.3f} vs {t['median_rtn']:.3f} (p={t['p_gptq_less']:.3g})" for t in g_less),
                "SUPPORTED" if (g_ok and g_sig) else ("WEAK (direction only)" if g_ok else "REFUTED")))
        return T1

    # -------------------------------------------------------------- behaviour / Rashomon set (doc 2)
    def rashomon(self):
        base = self.beh["base"]
        ids = [r["id"] for r in base["rows"]]
        piv, fl, d0, primary = self.floors()
        rows = []
        for v, d in self.beh.items():
            if v == "base":
                continue
            t1 = self.top1[v]
            agree = np.mean([t1[i] == self.top1["base"][i] for i in ids])
            acc = np.mean([r["correct"] for r in d["rows"]])
            dlp = np.mean([r["top1_lp"] for r in d["rows"]]) - np.mean([r["top1_lp"] for r in base["rows"]])
            rows.append(dict(variant=v, label=self.label(v), role=self.V[v]["role"], bits=self.V[v]["bits"],
                             rel_weight_error=d.get("rel_weight_error"), val_loss=d["val_loss"],
                             d_val_loss=d["val_loss"] - base["val_loss"], top1_agree=agree, flip_rate=1 - agree,
                             accuracy=acc, d_top1_logprob=dlp,
                             median_KL=float(np.nanmedian([r.get("kl_from_base", np.nan) for r in d["rows"]])),
                             median_TV=float(np.nanmedian([r.get("tv_from_base", np.nan) for r in d["rows"]])),
                             median_dE=float(np.nanmedian(piv[v])) if v in piv else np.nan))
        rows.insert(0, dict(variant="base", label="BF16", role="reference", bits=16, rel_weight_error=0, val_loss=base["val_loss"],
                            d_val_loss=0.0, top1_agree=1.0, flip_rate=0.0, accuracy=np.mean([r["correct"] for r in base["rows"]]),
                            d_top1_logprob=0.0, median_dE=0.0))
        B = self.table(pd.DataFrame(rows), "behavior_vs_circuit_fidelity")
        self.summary["behavior"] = rows
        # empirical Rashomon set R_eps and multiplicity
        cand = [v for v in self.quant_variants() if v in self.beh]
        out = []
        taus = sorted(set([round(x, 3) for x in d0.values()] + [0.3, 0.5, 0.7]))
        for eps in (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1.0):
            R = [v for v in cand if self.beh[v]["val_loss"] <= base["val_loss"] + eps]
            preds = np.array([[self.top1[v][i] for v in R] for i in ids]) if R else np.zeros((len(ids), 0))
            ref = np.array([self.top1["base"][i] for i in ids])
            A_eps = M.predictive_ambiguity(preds, ref) if R else 0.0
            members = ["base"] + R
            S_ = [i for i in self.sel["main"] if all(self.agrees(v, i) for v in R) and self.S("base", i) is not None]
            pair_d = []
            for i in S_:
                ss = {v: self.S(v, i) for v in members}
                if any(s is None for s in ss.values()):
                    continue
                pd_ = []
                for a, b in itertools.combinations(members, 2):
                    if (i, a, b) not in self._pair_memo:
                        self._pair_memo[(i, a, b)] = M.compare(ss[a], ss[b], self.gi)["d_E"]
                    pd_.append(self._pair_memo[(i, a, b)])
                pair_d.append(pd_)
            PD = np.array(pair_d) if pair_d else np.zeros((0, 0))
            r = dict(eps=eps, R=",".join(R), n_R=len(R), A_eps=A_eps, n_S=len(PD))
            for tau in taus:
                r[f"M(tau={tau})"] = M.explanation_multiplicity(PD, tau) if len(PD) else np.nan
            out.append(r)
            if eps == 1.0:
                self._pd_full, self._members_full = PD, members
        self.table(pd.DataFrame(out), "rashomon_set_multiplicity")
        self.summary["rashomon"] = out
        # dependence on number of configurations
        if getattr(self, "_pd_full", None) is not None and len(self._pd_full) and primary:
            mem = self._members_full
            pairs = list(itertools.combinations(range(len(mem)), 2))
            res = []
            rng = np.random.default_rng(0)
            for m in range(2, len(mem) + 1):
                vals = []
                subsets = list(itertools.combinations(range(len(mem)), m))
                if len(subsets) > 60:
                    subsets = [tuple(sorted(rng.choice(len(mem), m, replace=False))) for _ in range(60)]
                for sub in subsets:
                    cols = [k for k, (a, b) in enumerate(pairs) if a in sub and b in sub]
                    vals.append(M.explanation_multiplicity(self._pd_full[:, cols], d0[primary]))
                res.append(dict(n_configs=m, M_mean=float(np.mean(vals)), M_min=float(np.min(vals)), M_max=float(np.max(vals))))
            R_ = pd.DataFrame(res)
            self.table(R_, "multiplicity_vs_n_configs")
            plt.figure(figsize=(4.5, 3.2))
            plt.plot(R_.n_configs, R_.M_mean, "o-", color=PAL[0])
            plt.fill_between(R_.n_configs, R_.M_min, R_.M_max, color=PAL[0], alpha=0.2)
            plt.xlabel("# configurations in Rashomon set (incl. BF16)")
            plt.ylabel(f"M(ε=all, τ=δ0({primary}))")
            plt.title("F7  Multiplicity grows with the deployment set")
            self.fig("F7_multiplicity_vs_nconfigs")
        # behavioural vs circuit fidelity figure (doc 2, Fig. 2)
        bb = B[(B.variant != "base") & B.median_dE.notna()]
        if len(bb):
            plt.figure(figsize=(5.2, 3.8))
            for i, (_, r) in enumerate(bb.iterrows()):
                c = "#999999" if r.role.startswith("noise") else PAL[i % len(PAL)]
                plt.scatter(r.top1_agree, 1 - r.median_dE, color=c, s=40, zorder=3)
                plt.annotate(r.label, (r.top1_agree, 1 - r.median_dE), fontsize=6, xytext=(3, 3), textcoords="offset points")
            plt.xlabel("behavioural fidelity: top-1 agreement with BF16")
            plt.ylabel("circuit fidelity: median edge Jaccard")
            plt.title("F6  Behaviour is preserved more than mechanism")
            self.fig("F6_behavior_vs_circuit_fidelity")
        return B

    # -------------------------------------------------------------- per-layer survival (F4)
    def layers(self):
        nL = self.cfg["n_layers"]
        vs = [v for v in self.quant_variants() + self.noise_variants("noise_n3") + self.noise_variants("noise_n2")]
        mat, labels = [], []
        for v in vs:
            acc = []
            for pid in self.sel["main"]:
                b, s = self.S("base", pid), self.S(v, pid)
                if b is None or s is None or not self.agrees(v, pid):
                    continue
                acc.append(M.layer_edge_survival(b, s, self.gi, nL))
            if acc:
                mat.append(np.nanmean(np.array(acc), axis=0))
                labels.append(self.label(v))
        if not mat:
            return
        Mx = np.array(mat)
        self.table(pd.DataFrame(Mx, columns=[f"L{l}" for l in range(nL)] + ["logit"], index=labels).reset_index(), "F4_layer_edge_survival")
        plt.figure(figsize=(8, 0.4 * len(labels) + 1.4))
        im = plt.imshow(Mx, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(im, label="fraction of BF16 edges surviving")
        plt.yticks(range(len(labels)), labels, fontsize=7)
        plt.xticks(range(nL + 1), [str(l) for l in range(nL)] + ["logit"], fontsize=6)
        plt.xlabel("layer of the edge's target node")
        plt.title("F4  Edge survival by layer")
        self.fig("F4_layer_edge_survival_heatmap")

    # -------------------------------------------------------------- interventions / RQ3, RQ5, matrix
    def load_interventions(self):
        rows = []
        d = self.P["interventions"]
        for v in os.listdir(d):
            vd = os.path.join(d, v)
            if os.path.isdir(vd):
                for f in os.listdir(vd):
                    if f.endswith(".json"):
                        rows += json.load(open(os.path.join(vd, f)))
        self.I = pd.DataFrame(rows)
        if len(self.I):
            self.I.to_csv(os.path.join(self.P["results"], "interventions.csv"), index=False)
        return self.I

    def transfer_table(self, metric="dlogit_y"):
        I = self.I
        b = I[I.variant == "base"][["prompt_id", "intervention", metric, "flip"]].rename(
            columns={metric: "d0", "flip": "flip0"})
        q = I[I.variant != "base"].merge(b, on=["prompt_id", "intervention"], how="inner")
        q["dq"] = q[metric]
        eps = 0.1
        q["Tr"] = np.where(q.d0.abs() > eps, q.dq / q.d0, np.nan)
        q["T_clip"] = q["Tr"].clip(-3, 3)
        q["sign_agree"] = (np.sign(q.dq) == np.sign(q.d0)).astype(float)
        q["abs_diff"] = (q.dq - q.d0).abs()
        q["flip_transfer"] = ((q.flip == 1) & (q.flip0 == 1)).astype(float)
        cols = [c for c in ["pid", "variant", "d_E", "d_V", "d_w", "d_err", "kl", "d_fvu", "d_margin"] if c in self.D]
        dm = self.D[(self.D.set == "main") & (self.D.grid == self.gi)][cols]
        q = q.merge(dm.rename(columns={"pid": "prompt_id"}), on=["prompt_id", "variant"], how="left")
        return q

    def rq3(self):
        I = self.load_interventions()
        if not len(I):
            self.notes.append("No intervention results found (RQ3/RQ5 skipped).")
            return
        k = self.cfg["primary_k"]
        prim = f"top{k}_ablate"
        rows_all = []
        for metric in ("dlogit_y", "dld"):
            q = self.transfer_table(metric)
            qv = self.quant_variants()
            qq = q[(q.intervention == prim) & (q.variant.isin(qv))]
            sp = S.spearman_ci(qq["Tr"].values, qq["d_E"].values, self.cfg["n_boot"])  # rho(T, d)
            me = S.mixed_effects(qq.assign(Tc=qq["T_clip"]), "Tc", "d_E", "prompt_id")
            # same slope after controlling for output shift (KL), lens misfit (ΔFVU) and error-mass change:
            # if it vanishes, "transfer fails where graphs differ" is explained by the instrument, not the mechanism
            adj = S.mixed_effects_adjusted(qq.assign(Tc=qq["T_clip"]), "Tc", "d_E", ["kl", "d_fvu", "d_err"], "prompt_id")
            rows_all.append(dict(metric=metric, intervention=prim, **{f"spearman_{k_}": v for k_, v in sp.items()},
                                 **{f"mixed_{k_}": v for k_, v in me.items()},
                                 **{f"adjusted_{k_}": v for k_, v in adj.items()}))
            if metric == "dlogit_y":
                self.Q = q
                ok = sp["rho"] < -0.3 and sp["hi"] < 0
                null = abs(sp["rho"]) < 0.1 if sp["rho"] == sp["rho"] else None
                self.verdicts.append(("H3", f"Spearman rho(T, d_E) = {sp['rho']:.3f} [{sp['lo']:.3f}, {sp['hi']:.3f}], n={sp['n']}; "
                                      f"mixed-effects slope {me['slope']:.3f} (p={me['p']:.3g}); adjusted for "
                                      f"[{adj['covariates']}] slope {adj['slope']:.3f} (p={adj['p']:.3g})",
                                      "SUPPORTED" if ok else ("REFUTED (graph change cosmetic)" if null else "REFUTED")))
        self.table(pd.DataFrame(rows_all), "rq3_transfer_vs_distance")
        q = self.Q
        # per variant x intervention summary
        g = q.groupby(["variant", "intervention"]).agg(
            n=("Tr", "size"), median_T=("Tr", "median"), sign_agree=("sign_agree", "mean"),
            median_abs_diff=("abs_diff", "median"), flip_transfer=("flip_transfer", "mean"),
            p_flip_q=("flip", "mean"), p_flip_0=("flip0", "mean"), median_dE=("d_E", "median"),
            n_active=("n_active_here", "sum"), n_feats=("n_feats", "sum")).reset_index()
        g["active_frac"] = g.n_active / g.n_feats.replace(0, np.nan)
        self.table(g, "rq3_transfer_by_variant_intervention")
        self.summary["rq3_by_variant"] = g[g.intervention == prim].to_dict("records")
        # F3 scatter
        qv = self.quant_variants()
        qq = q[(q.intervention == prim) & (q.variant.isin(qv))].dropna(subset=["T_clip", "d_E"])
        if len(qq):
            plt.figure(figsize=(5.4, 3.9))
            tasks = sorted(qq.task.unique())
            for i, t in enumerate(tasks):
                s = qq[qq.task == t]
                plt.scatter(s.d_E, s.T_clip, s=14, alpha=0.7, color=PAL[i % len(PAL)], label=t)
            if qq.d_E.nunique() > 1:
                c = np.polyfit(qq.d_E, qq.T_clip, 1)
                xs = np.linspace(qq.d_E.min(), qq.d_E.max(), 50)
                plt.plot(xs, np.polyval(c, xs), color="black", lw=1.2, label=f"OLS slope {c[0]:.2f}")
            plt.axhline(1, color="grey", ls=":", lw=1)
            plt.xlabel("edge distance d_E (BF16 vs variant)")
            plt.ylabel(f"transfer ratio T = Δq/Δ0 ({prim}, clipped ±3)")
            plt.title("F3  Do BF16 interventions transfer when the graph changed?")
            plt.legend(fontsize=7, frameon=False)
            self.fig("F3_transfer_vs_distance")
        # RQ5: consensus vs fragile features; random baseline
        res5 = []
        cons, frag = f"cons{k}_ablate", f"frag{k}_ablate"
        qc = q[q.variant.isin(qv)]
        a = qc[qc.intervention == cons].set_index(["prompt_id", "variant"])
        b_ = qc[qc.intervention == frag].set_index(["prompt_id", "variant"])
        ii = a.index.intersection(b_.index)
        if len(ii):
            ea = (a.loc[ii, "T_clip"] - 1).abs()
            eb = (b_.loc[ii, "T_clip"] - 1).abs()
            m = ~(ea.isna() | eb.isna())
            diff, p = S.perm_test_paired(eb[m].values, ea[m].values, self.cfg["n_perm"])
            res5.append(dict(comparison="|T-1| fragile minus consensus", n=int(m.sum()), mean_diff=diff, p=p,
                             median_err_consensus=float(ea[m].median()), median_err_fragile=float(eb[m].median()),
                             sign_agree_consensus=float(a.loc[ii, "sign_agree"].mean()),
                             sign_agree_fragile=float(b_.loc[ii, "sign_agree"].mean())))
            self.verdicts.append(("RQ5", f"consensus features transfer better than fragile ones: median |T-1| "
                                  f"{float(ea[m].median()):.3f} vs {float(eb[m].median()):.3f} (p={p:.3g})",
                                  "SUPPORTED" if (p < 0.05 and diff > 0) else "NOT SUPPORTED"))
        base_rows = self.I[self.I.variant == "base"]
        for kk in self.cfg["topk"]:
            t_ = base_rows[base_rows.intervention == f"top{kk}_ablate"].set_index("prompt_id").dlogit_y.abs()
            r_ = base_rows[base_rows.intervention == f"rand{kk}_ablate"].set_index("prompt_id").dlogit_y.abs()
            jj = t_.index.intersection(r_.index)
            if len(jj):
                diff, p = S.perm_test_paired(t_.loc[jj].values, r_.loc[jj].values, self.cfg["n_perm"])
                res5.append(dict(comparison=f"BF16 |Δlogit| top{kk} minus random{kk} (graph validity)", n=len(jj),
                                 mean_diff=diff, p=p, median_err_consensus=float(t_.loc[jj].median()),
                                 median_err_fragile=float(r_.loc[jj].median())))
        self.table(pd.DataFrame(res5), "rq5_consensus_and_random_baselines")
        # cross-precision transfer matrix
        srcs = [v for v in self.cfg["cross_variants"]]
        Mx = np.full((len(srcs), len(srcs)), np.nan)
        I2 = self.I
        for i, s in enumerate(srcs):
            own = I2[(I2.variant == s) & (I2.intervention == f"src:{s}")].set_index("prompt_id").dlogit_y
            for j, t in enumerate(srcs):
                tgt = I2[(I2.variant == t) & (I2.intervention == f"src:{s}")].set_index("prompt_id").dlogit_y
                jj = own.index.intersection(tgt.index)
                if len(jj):
                    ok = own.loc[jj].abs() > 0.1
                    if ok.any():
                        Mx[i, j] = float(np.median((tgt.loc[jj][ok] / own.loc[jj][ok]).clip(-3, 3)))
        if np.isfinite(Mx).any():
            lab = [self.label(s) for s in srcs]
            self.table(pd.DataFrame(Mx, index=lab, columns=lab).reset_index(), "transfer_matrix")
            plt.figure(figsize=(5, 4.2))
            im = plt.imshow(Mx, cmap="viridis", vmin=0, vmax=1.5)
            plt.colorbar(im, label="median Δ_target / Δ_source")
            plt.xticks(range(len(lab)), lab, rotation=45, ha="right", fontsize=7)
            plt.yticks(range(len(lab)), lab, fontsize=7)
            for i in range(len(lab)):
                for j in range(len(lab)):
                    if np.isfinite(Mx[i, j]):
                        plt.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
            plt.xlabel("model intervened on")
            plt.ylabel("model whose graph chose the features")
            plt.title("F8  Cross-precision intervention transfer")
            self.fig("F8_transfer_matrix")
        # steering transfer by scale
        st = q[q.intervention.str.contains("steer") & q.variant.isin(qv)]
        if len(st):
            self.table(st.groupby(["intervention", "variant"]).agg(median_T=("Tr", "median"),
                                                                   sign_agree=("sign_agree", "mean")).reset_index(), "steering_transfer")

    # -------------------------------------------------------------- RQ4: error mass as flip signal
    def rq4(self):
        d = self.D[(self.D.grid == self.gi) & (self.D.set.isin(["main", "flip"]))]
        fv = [v for v in self.cfg["flip_variants"] if v not in self.dropped]
        d = d[d.variant.isin(fv)].copy()
        if not len(d):
            self.notes.append("RQ4 skipped: no flip-variant graphs.")
            return
        d["label"] = 1 - d.agree
        res = []
        # does error mass rise on agreeing prompts?
        for v in fv:
            x = d[(d.variant == v) & (d.agree == 1)].d_err.values
            if len(x):
                m, p = S.perm_test_paired(x, np.zeros_like(x), self.cfg["n_perm"])
                res.append(dict(analysis="error-mass change on agreeing prompts", variant=v, n=len(x), mean_d_err=m,
                                median_d_err=float(np.median(x)), p_greater_0=p))
        raw = S.raw_auroc(d.d_err.values, d.label.values)
        cv1 = S.grouped_cv_auroc(d[["d_err"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        cv2 = S.grouped_cv_auroc(d[["d_err", "d_E"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        cv3 = S.grouped_cv_auroc(d[["d_err", "err_a"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        res.append(dict(analysis="AUROC raw Δε (no fitting)", variant="pooled", n=len(d), auroc=raw, n_pos=int(d.label.sum())))
        for name, cv in (("logistic [Δε] grouped-CV", cv1), ("logistic [Δε, d_E] grouped-CV", cv2), ("logistic [Δε, ε_BF16] grouped-CV", cv3)):
            res.append(dict(analysis=name, variant="pooled", n=cv["n"], n_pos=cv["n_pos"], auroc=cv["auroc"], lo=cv["lo"], hi=cv["hi"]))
        # baselines a reviewer will ask for: does Δε add anything beyond the output distribution itself?
        # (the variant's own margin is excluded: its sign IS the flip label)
        base_cv = {}
        dd = d.dropna(subset=["kl", "bf16_margin"]) if {"kl", "bf16_margin"} <= set(d.columns) else d.iloc[:0]
        if len(dd):
            for name, cols in (("baseline logistic [KL(BF16||q)] grouped-CV", ["kl"]),
                               ("baseline logistic [BF16 margin] grouped-CV", ["bf16_margin"]),
                               ("baseline logistic [KL, BF16 margin] grouped-CV", ["kl", "bf16_margin"]),
                               ("logistic [Δε, KL, BF16 margin] grouped-CV", ["d_err", "kl", "bf16_margin"])):
                cv = S.grouped_cv_auroc(dd[cols].values, dd.label.values, dd.group.values, self.cfg["cv_folds"])
                base_cv[name] = cv
                res.append(dict(analysis=name, variant="pooled", n=cv["n"], n_pos=cv["n_pos"], auroc=cv["auroc"], lo=cv["lo"], hi=cv["hi"]))
        for v in fv:
            dv = d[d.variant == v]
            res.append(dict(analysis="AUROC raw Δε", variant=v, n=len(dv), n_pos=int(dv.label.sum()),
                            auroc=S.raw_auroc(dv.d_err.values, dv.label.values)))
        self.table(pd.DataFrame(res), "rq4_error_mass_flip_prediction")
        self.summary["rq4"] = [{k: v for k, v in r.items()} for r in res]
        au = cv1["auroc"]
        if au == au:
            bl = base_cv.get("baseline logistic [KL, BF16 margin] grouped-CV", {}).get("auroc", float("nan"))
            fu = base_cv.get("logistic [Δε, KL, BF16 margin] grouped-CV", {}).get("auroc", float("nan"))
            self.verdicts.append(("H4", f"grouped-CV AUROC(Δε -> flip) = {au:.3f} [{cv1['lo']:.3f}, {cv1['hi']:.3f}] "
                                  f"(n={cv1['n']}, flips={cv1['n_pos']}); raw AUROC {raw:.3f}; "
                                  f"output-only baseline [KL, BF16 margin] {bl:.3f} -> with Δε {fu:.3f}",
                                  "SUPPORTED" if au > 0.65 else ("REFUTED" if au <= 0.55 else "INCONCLUSIVE")))
            if bl == bl and fu == fu:
                self.verdicts.append(("H4 (beyond output shift)", f"adding Δε to [KL, BF16 margin] changes AUROC by {fu - bl:+.3f}",
                                      "ADDS SIGNAL" if fu - bl > 0.02 else "NO ADDED SIGNAL"))
        else:
            self.verdicts.append(("H4", f"not enough flips to evaluate (n_pos={cv1['n_pos']})", "INCONCLUSIVE"))
        # F5 ROC
        from sklearn.metrics import roc_curve
        plt.figure(figsize=(4.2, 4))
        for name, cv, c in (("Δε", cv1, PAL[0]), ("Δε + d_E", cv2, PAL[1])):
            if cv["scores"] is not None:
                fpr, tpr, _ = roc_curve(d.label.values, cv["scores"])
                plt.plot(fpr, tpr, color=c, label=f"{name} (AUROC {cv['auroc']:.2f})")
        plt.plot([0, 1], [0, 1], color="grey", ls=":")
        plt.xlabel("false positive rate")
        plt.ylabel("true positive rate")
        plt.title("F5  Error-node mass predicts answer flips")
        plt.legend(fontsize=7, frameon=False)
        self.fig("F5_roc_error_mass")

    # -------------------------------------------------------------- ablations, FVU, adaptation, kernel
    def ablations(self):
        d = self.D[(self.D.set.isin(["main", "ablation"])) & (self.D.grid == self.gi) & (self.D.agree == 1)]
        ids = self.sel["ablation"]
        d = d[d.pid.isin(ids)]
        vs = ["int4_rtn"] + [v for v in self.cfg["variants_ablation"]]
        g = d[d.variant.isin(vs)].groupby("variant").agg(n=("d_E", "size"), median_dE=("d_E", "median"),
                                                         median_dV=("d_V", "median"), median_derr=("d_err", "median")).reindex(vs).reset_index()
        g["label"] = [self.label(v) for v in g.variant]
        self.table(g, "ablation_component_layer")
        if g.median_dE.notna().any():
            plt.figure(figsize=(5.5, 3))
            plt.barh(g.label, g.median_dE, color=[PAL[0]] + [PAL[2]] * (len(g) - 1))
            plt.xlabel("median d_E vs BF16 (ablation prompts)")
            plt.title("Which component / layers drive divergence (INT4-RTN applied partially)")
            self.fig("F9_ablation_component_layer")

    def fvu(self):
        rows = []
        for f in os.listdir(self.P["fvu"]):
            if f.endswith(".json"):
                rows += json.load(open(os.path.join(self.P["fvu"], f)))
        if not rows:
            self.notes.append("No FVU results.")
            return
        F = pd.DataFrame(rows)
        base = F[F.variant == "base"].set_index("layer")
        F["d_fvu"] = F.apply(lambda r: r.fvu - base.fvu.get(r.layer, np.nan), axis=1)
        self.table(F, "fvu_per_layer")
        g = F.groupby("variant").agg(mean_fvu=("fvu", "mean"), mean_d_fvu=("d_fvu", "mean"), mean_l0=("l0", "mean"),
                                     mean_cos=("cos", "mean")).reset_index()
        piv = self.dmain()
        g["median_dE"] = [float(np.nanmedian(piv[v])) if v in piv else np.nan for v in g.variant]
        g["label"] = [self.label(v) for v in g.variant]
        self.table(g, "fvu_summary_vs_graph_distance")
        self.summary["fvu"] = g.to_dict("records")
        sp = S.spearman_ci(g.mean_d_fvu.values, g.median_dE.values, 500)
        self.notes.append(f"Across variants, Spearman(ΔFVU, median d_E) = {sp['rho']:.2f} (n={sp['n']}). "
                          "Compare quantized variants with the N3 controls at the same perturbation norm: similar ΔFVU "
                          "but different d_E means the graph change is not just dictionary misfit.")
        plt.figure(figsize=(6, 3.6))
        show = [v for v in ["base", "int8_rtn", "int4_rtn", "nf4", "gptq4", "int3_rtn", "gptq3", "gauss_s0", "shuffle_s0"] if v in set(F.variant)]
        for i, v in enumerate(show):
            s = F[F.variant == v].sort_values("layer")
            plt.plot(s.layer, s.fvu, label=self.label(v), color="#999999" if self.V.get(v, {}).get("role", "").startswith("noise") else PAL[i % len(PAL)],
                     ls="--" if self.V.get(v, {}).get("role", "").startswith("noise") else "-")
        plt.xlabel("layer")
        plt.ylabel("transcoder FVU")
        plt.title("Frozen-transcoder fit under quantization (mismatch control)")
        plt.legend(fontsize=6, frameon=False, ncol=2)
        self.fig("F10_fvu_per_layer")

    def adapt(self):
        rows = []
        for f in os.listdir(self.P["adapt"]):
            if f.endswith(".json"):
                rows += json.load(open(os.path.join(self.P["adapt"], f)))
        if rows:
            Ad = pd.DataFrame(rows)
            self.table(Ad, "adapt_per_layer")
            self.table(Ad.groupby("variant").agg(fvu_before=("fvu_before", "mean"), fvu_after=("fvu_after", "mean"),
                                                 l0_before=("l0_before", "mean"), l0_after=("l0_after", "mean"),
                                                 self_cos=("self_cos_mean", "mean"), frac_cos_gt_0p9=("frac_cos_gt_0p9", "mean"),
                                                 n_drifted=("n_drifted", "sum"), n_one_to_many=("n_one_to_many", "sum")).reset_index(),
                       "adapt_alignment_summary")
            fc = float(Ad.frac_cos_gt_0p9.mean())
            self.verdicts.append(("Adaptation validity", f"mean fraction of features with decoder self-cosine > 0.9 "
                                  f"after adaptation = {fc:.1%}; mean steps used "
                                  f"{Ad.steps_used.mean() if 'steps_used' in Ad else float('nan'):.0f}",
                                  "FEATURE IDS PRESERVED" if fc >= 0.9 else "FEATURE DRIFT: interpret F11 with care"))
        d = self.D[self.D.set == "adapt"]
        ids = self.sel["adapt"]
        out, dec = [], []
        floor = self.delta0.get(self.primary_floor, np.nan) if getattr(self, "primary_floor", None) else np.nan
        for q in [x for x in self.cfg["adapt_variants"] if x != "base"]:
            orig = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.variant == q) & self.D.pid.isin(ids)]
            dq = d[d.adapt_q == q] if "adapt_q" in d.columns else d.iloc[:0]
            if len(orig):
                out.append(dict(variant=q, comparison=f"BF16 vs {q} (frozen BF16 transcoders)", n=len(orig),
                                median_dE=float(orig.d_E.median()), median_dErr=float(orig.d_err.median())))
            for tag, g in dq.groupby("variant"):
                out.append(dict(variant=q, comparison=tag.replace("ADAPT:", ""), n=len(g), median_dE=float(g.d_E.median()),
                                median_dErr=float(g.d_err.median())))
            # decomposition on paired prompts: total = d(BF16, q | frozen); model part = d(BF16+adapt, q+adapt)
            # (each model read with a dictionary fitted to it); lens part = total - model part
            tot = orig.set_index("pid").d_E
            mod = dq[dq.variant == f"ADAPT:base+adapt|{q}+adapt"].set_index("pid").d_E
            jj = tot.index.intersection(mod.index)
            if len(jj):
                T_, M_ = tot.loc[jj].values, mod.loc[jj].values
                frac = S.bootstrap_fn_ci(len(jj), lambda ii: float(np.median(M_[ii]) / max(np.median(T_[ii]), 1e-9)), self.cfg["n_boot"])
                dec.append(dict(variant=q, n=len(jj), total_dE=float(np.median(T_)), model_dE=float(np.median(M_)),
                                lens_dE=float(np.median(T_) - np.median(M_)), model_fraction=frac[0],
                                model_fraction_lo=frac[1], model_fraction_hi=frac[2], delta0=floor))
                self.verdicts.append((f"Model vs lens ({self.label(q)})",
                                      f"median d_E frozen {np.median(T_):.3f} -> adapted {np.median(M_):.3f}; model share "
                                      f"{frac[0]:.0%} [{frac[1]:.0%}, {frac[2]:.0%}] (n={len(jj)}, δ0={floor:.3f})",
                                      "NO CHANGE BEYOND FLOOR (frozen d_E <= δ0)" if not np.median(T_) > floor else
                                      ("CHANGE PERSISTS (mechanism)" if np.median(M_) > floor else "MOSTLY LENS MISFIT")))
        if out:
            self.table(pd.DataFrame(out), "adapt_2x2")
            self.summary["adapt_2x2"] = out
        if dec:
            self.table(pd.DataFrame(dec), "adapt_decomposition_model_vs_lens")
            self.summary["adapt_decomposition"] = dec
            Dd = pd.DataFrame(dec)
            plt.figure(figsize=(4.8, 0.5 * len(Dd) + 1.6))
            y = np.arange(len(Dd))
            plt.barh(y, Dd.model_dE, color=PAL[0], label="model change (adapted transcoders)")
            plt.barh(y, Dd.lens_dE, left=Dd.model_dE, color="#bbbbbb", label="transcoder misfit")
            if floor == floor:
                plt.axvline(floor, color="black", ls=":", lw=1, label=f"δ0({self.primary_floor})")
            plt.yticks(y, [self.label(v) for v in Dd.variant])
            plt.xlabel("median d_E vs BF16")
            plt.title("F11  How much of the graph change is the model vs the lens?")
            plt.legend(fontsize=7, frameon=False)
            self.fig("F11_model_vs_lens_decomposition")

    def kernel(self):
        p = os.path.join(self.P["kernel"], "result.json")
        if os.path.exists(p):
            k = json.load(open(p))
            self.summary["kernel_check"] = k
            self.table(pd.DataFrame([k]), "kernel_check")

    def timing(self):
        rows = []
        for f in os.listdir(self.P["timing"]):
            d = json.load(open(os.path.join(self.P["timing"], f)))
            rows.append(dict(job=f[:-5], mean_seconds=d["mean"], n=d["n"]))
        if rows:
            T = pd.DataFrame(rows)
            self.table(T, "timing_graphs")
            m = float(np.average(T.mean_seconds, weights=T.n))
            self.summary["timing"] = dict(mean_graph_seconds=m,
                                          proposal_scale_gpu_hours=6000 * m / 3600)

    def power(self):
        n = len(self.sel["main"])
        self.summary["power"] = dict(
            n_traced_main=n,
            power_n200_diff10_disc30=S.power_paired_proportions(200, 0.10, 0.30),
            power_actual_n_diff10_disc30=S.power_paired_proportions(max(n, 1), 0.10, 0.30),
        )

    # -------------------------------------------------------------- Figure 1: side-by-side graphs
    def figure1(self):
        ex = self.sel.get("examples") or self.sel["main"][:1]
        if not ex:
            return
        pid = ex[0]
        b, q = self.S("base", pid), self.S("int4_rtn", pid)
        if b is None or q is None:
            return
        toks = b.meta["input_tokens"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, (s, other, title) in zip(axes, ((b, q, "BF16"), (q, b, "INT4-RTN g128"))):
            d_, s_, w_, _ = s.edges_at(self.gi)
            od, os_, _, _ = other.edges_at(self.gi)
            shared = set(zip(od.tolist(), os_.tolist()))
            nk, _ = s.nodes_at(self.gi)
            onk = set(other.nodes_at(self.gi)[0].tolist())

            def xy(k):
                t, l, p, f = dec_key(np.array([k]))
                t, l, p, f = int(t[0]), int(l[0]), int(p[0]), int(f[0])
                y = {0: l + 1, 1: l + 1, 2: 0, 3: self.cfg["n_layers"] + 1}[t]
                jitter = ((f * 2654435761) % 1000) / 1000 * 0.6 - 0.3 if t == 0 else (0.35 if t == 1 else 0)
                return p + jitter, y

            order = np.argsort(np.abs(w_))[-400:]
            for i in order:
                (x0, y0), (x1, y1) = xy(s_[i]), xy(d_[i])
                sh = (int(d_[i]), int(s_[i])) in shared
                ax.plot([x0, x1], [y0, y1], color="#bbbbbb" if sh else (PAL[0] if title == "BF16" else PAL[1]),
                        lw=0.4 if sh else 0.8, alpha=0.5 if sh else 0.8, zorder=1)
            for k in nk.tolist():
                x, y = xy(k)
                t = int(dec_key(np.array([k]))[0][0])
                mk = {0: "o", 1: "s", 2: "^", 3: "*"}[t]
                ax.scatter(x, y, s=10 if t < 2 else 30, marker=mk, zorder=2,
                           color="#555555" if k in onk else (PAL[0] if title == "BF16" else PAL[1]))
            ax.set_title(f"{title}: {s.meta['n_nodes_default']} nodes, {s.meta['n_edges_default']} edges, "
                         f"ε={s.meta['error_mass']:.2f}", fontsize=8)
            ax.set_xticks(range(len(toks)))
            ax.set_xticklabels([self._tok(t) for t in toks], rotation=60, fontsize=6)
            ax.set_xlabel("token position")
        axes[0].set_ylabel("layer (0 = embeddings, top = logit)")
        dd = M.compare(b, q, self.gi)
        fig.suptitle(f"F0  Same answer, different graph: '{self.prompts[pid]['prompt']}'  "
                     f"(edge Jaccard {dd['J_E']:.2f}; grey = shared, colour = unique)", fontsize=9)
        self.fig("F0_side_by_side_graphs")

    def _tok(self, t):
        if not hasattr(self, "_tokzr"):
            try:
                from transformers import AutoTokenizer
                self._tokzr = AutoTokenizer.from_pretrained(self.cfg["model_name"])
            except Exception:
                self._tokzr = None
        return self._tokzr.decode([t]) if self._tokzr else str(t)

    # -------------------------------------------------------------- report
    def report(self):
        L = []
        cfg = self.cfg
        L.append(f"# Rashomon Circuits — results ({cfg['preset']})\n")
        L.append(f"Model `{cfg['model_name']}` + frozen transcoders `{cfg['transcoder_set']}`, dtype {cfg['dtype']}. "
                 "Quantization is **simulated** (weights quantized, then dequantized back into the BF16 model).\n")
        L.append("**Question.** When a quantized model gives the same top-1 answer as BF16, does its attribution graph "
                 "(the features and edges that produce the answer) change by more than calibrated noise, and how much "
                 "of that change is the model itself versus the BF16-trained transcoders fitting it worse?\n")
        L.append("- **H1** graphs of agreeing INT4/NF4 variants differ beyond the primary noise floor (N3, matched-norm "
                 "perturbations) on at least 30% of prompts.\n"
                 "- **H2** divergence grows as bits shrink, and GPTQ < RTN at equal bits (common-agreement prompts).\n"
                 "- **H3** interventions chosen on the BF16 graph transfer worse where the graph changed more "
                 "(also after controlling for KL, ΔFVU and Δε).\n"
                 "- **H4** the error-node mass change Δε predicts answer flips, beyond output-only baselines "
                 "(KL, BF16 margin).\n"
                 "- **Model vs lens**: transcoders re-fitted to each model split the graph change into a model part "
                 "and a transcoder-misfit part.\n")
        ntask = defaultdict(int)
        for i in self.sel["main"]:
            ntask[self.prompts[i]["task"]] += 1
        L.append(f"Sample sizes actually traced: main {len(self.sel['main'])} agreeing prompts "
                 f"({', '.join(f'{t}={n}' for t, n in sorted(ntask.items()))}; requested {cfg['n_agree_per_task']}/task), "
                 f"{len(self.sel['flip'])} flip prompts, {len(self.sel['ablation'])} ablation prompts, "
                 f"{len(self.sel['adapt'])} adaptation prompts. Default pruning (τ_n, τ_e) = {tuple(cfg['default_grid'])}. "
                 f"Positive control (BF16 graphs of two different same-task prompts): median d_E = "
                 f"{getattr(self, 'pos_ceiling', float('nan')):.3f}; this is the scale of a genuinely different circuit.\n")
        L.append("## Hypothesis verdicts\n")
        L.append("| Hypothesis | Evidence | Verdict |\n|---|---|---|")
        for h, e, v in self.verdicts:
            L.append(f"| {h} | {e} | **{v}** |")
        L.append("\n## Noise floors (95th percentile of d_E)\n")
        for k, v in getattr(self, "delta0", {}).items():
            L.append(f"- {k}: δ0 = {v:.4f}  (n = {len(self.floor_dists[k])})")
        L.append(f"- primary floor for H1: {getattr(self, 'primary_floor', None)} (fixed order N3 > N2 > N1; a floor "
                 "is skipped only if it is missing or degenerate with δ0 = 0)\n")
        L.append("## Agreement and selection\n")
        L.append("| variant | top-1 agreement with BF16 |\n|---|---|")
        for v, r in sorted(self.sel["agree_rates"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {self.label(v)} | {r:.3f} |")
        if self.sel.get("dropped"):
            L.append(f"\nDropped (agreement < {cfg['min_agree_rate']}): {self.sel['dropped']}\n")
        if "timing" in self.summary:
            t = self.summary["timing"]
            L.append(f"\n## Compute\nMean attribution time per graph: {t['mean_graph_seconds']:.1f}s -> proposal scale "
                     f"(6,000 graphs) ≈ {t['proposal_scale_gpu_hours']:.0f} GPU-hours on this hardware.\n")
        if "power" in self.summary:
            p = self.summary["power"]
            L.append(f"Power (McNemar, 10-pt ambiguity difference, 30% discordance): n=200 -> {p['power_n200_diff10_disc30']:.2f}; "
                     f"this run (n={p['n_traced_main']}) -> {p['power_actual_n_diff10_disc30']:.2f}.\n")
        if "kernel_check" in self.summary:
            L.append("## Real-kernel spot check (NF4)\n```\n" + json.dumps(self.summary["kernel_check"], indent=1) + "\n```\n")
        L.append("## Notes\n")
        for n in self.notes:
            L.append(f"- {n}")
        L.append("\n## Files\n")
        L.append("Tables: `results/tables/` (CSV + LaTeX). Figures: `results/figs/` (PNG + PDF): F0 side-by-side graphs, "
                 "F1 distance CDF vs floors, F2 ambiguity vs δ, F3 transfer vs distance, F4 per-layer edge survival, "
                 "F5 ROC error mass, F6 behaviour vs circuit fidelity, F7 multiplicity vs #configs, "
                 "F8 cross-precision transfer matrix, F9 component/layer ablation, F10 FVU per layer, "
                 "F11 model-vs-lens decomposition. "
                 "Raw: `results/distances.csv`, `results/interventions.csv`; circuit-tracer JSON for the example "
                 "graphs in `graph_json/` (open with `circuit_tracer.frontend.local_server.serve`).")
        txt = "\n".join(L)
        open(os.path.join(self.P["results"], "report.md"), "w", encoding="utf-8").write(txt)
        self.summary["verdicts"] = self.verdicts
        self.summary["notes"] = self.notes
        json.dump(self.summary, open(os.path.join(self.P["results"], "summary.json"), "w"), indent=1, default=float)
        try:
            print(txt, flush=True)
        except UnicodeEncodeError:          # e.g. a cp1252 Windows console; the file itself is UTF-8
            print(txt.encode("ascii", "replace").decode(), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    an = A(a.out)
    an.build_distances()
    for step in ("rq1", "rq2", "rashomon", "layers", "rq3", "rq4", "ablations", "fvu", "adapt", "kernel",
                 "timing", "power", "figure1"):
        try:
            getattr(an, step)()
        except Exception as e:
            an.notes.append(f"section `{step}` failed: {type(e).__name__}: {e}")
            traceback.print_exc()
    an.report()


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/config.py ==============================
'rashomon_circuits/config.py': r'''"""Presets, variant registry and paths.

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
''',
# ============================== rashomon_circuits/fvu.py ==============================
'rashomon_circuits/fvu.py': r'''"""Transcoder reconstruction quality per layer per variant (the transcoder-mismatch control).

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
''',
# ============================== rashomon_circuits/graphs.py ==============================
'rashomon_circuits/graphs.py': r'''"""Attribution graphs -> compact keyed summaries.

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
''',
# ============================== rashomon_circuits/interventions.py ==============================
'rashomon_circuits/interventions.py': r'''"""Intervention transfer (RQ3, RQ5, cross-precision matrix).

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
''',
# ============================== rashomon_circuits/kernel_check.py ==============================
'rashomon_circuits/kernel_check.py': r'''"""Real-kernel spot check (appendix; reviewer objection (b) "dequantized simulation != real kernels").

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
''',
# ============================== rashomon_circuits/metrics.py ==============================
'rashomon_circuits/metrics.py': r'''"""Graph distances and multiplicity metrics.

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
''',
# ============================== rashomon_circuits/modeling.py ==============================
'rashomon_circuits/modeling.py': r'''"""Model loading and variant switching.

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
''',
# ============================== rashomon_circuits/prompts.py ==============================
'rashomon_circuits/prompts.py': r'''"""Prompt families.

Every prompt is a dict: id, task, prompt, answer (expected continuation, leading space included when
it should be there), group (entity / concept / template id used for grouped CV splits so that closely
related prompts never straddle train and test), lang.

Headline tasks (proposal #1): two-hop factual recall, two-digit addition, multilingual antonyms (en/fr/zh,
in the style of the Biology paper). Extra tasks (proposal #2): single-hop recall, IOI, acronyms.
An external two-hop CSV (e.g. exported from TwoHopFact, arXiv 2402.16837) can be merged with
``RC_TWOHOP_CSV=/path/file.csv`` (columns: prompt, answer[, group]).
"""
from __future__ import annotations

import csv
import json
import os
import random

# ------------------------------------------------------------------ facts (hand-checked)
US_CITY_STATE = {
    "Dallas": "Texas", "Houston": "Texas", "El Paso": "Texas", "San Antonio": "Texas",
    "Chicago": "Illinois", "Miami": "Florida", "Tampa": "Florida", "Orlando": "Florida",
    "Seattle": "Washington", "Spokane": "Washington", "Worcester": "Massachusetts",
    "Detroit": "Michigan", "Savannah": "Georgia", "Tucson": "Arizona",
    "Colorado Springs": "Colorado", "Philadelphia": "Pennsylvania", "Pittsburgh": "Pennsylvania",
    "Los Angeles": "California", "San Francisco": "California", "San Diego": "California",
    "Las Vegas": "Nevada", "Reno": "Nevada", "New Orleans": "Louisiana", "Memphis": "Tennessee",
    "Cleveland": "Ohio", "Cincinnati": "Ohio", "Milwaukee": "Wisconsin", "Minneapolis": "Minnesota",
    "Eugene": "Oregon", "Baltimore": "Maryland", "Charlotte": "North Carolina",
    "Louisville": "Kentucky", "Omaha": "Nebraska", "Wichita": "Kansas", "Tulsa": "Oklahoma",
    "Albuquerque": "New Mexico", "Anchorage": "Alaska", "Buffalo": "New York", "Newark": "New Jersey",
    "Fargo": "North Dakota", "Sioux Falls": "South Dakota", "Billings": "Montana",
    "Cedar Rapids": "Iowa", "Bridgeport": "Connecticut", "Hilo": "Hawaii", "Provo": "Utah",
    "Laramie": "Wyoming", "Fort Wayne": "Indiana", "St. Louis": "Missouri",
    "Virginia Beach": "Virginia",
}
STATE_CAPITAL = {
    "Texas": "Austin", "Illinois": "Springfield", "Florida": "Tallahassee", "Washington": "Olympia",
    "Massachusetts": "Boston", "Michigan": "Lansing", "Georgia": "Atlanta", "Arizona": "Phoenix",
    "Colorado": "Denver", "Pennsylvania": "Harrisburg", "California": "Sacramento",
    "Nevada": "Carson City", "Louisiana": "Baton Rouge", "Tennessee": "Nashville", "Ohio": "Columbus",
    "Wisconsin": "Madison", "Minnesota": "Saint Paul", "Oregon": "Salem", "Maryland": "Annapolis",
    "North Carolina": "Raleigh", "Kentucky": "Frankfort", "Nebraska": "Lincoln", "Kansas": "Topeka",
    "Oklahoma": "Oklahoma City", "New Mexico": "Santa Fe", "Alaska": "Juneau", "New York": "Albany",
    "New Jersey": "Trenton", "North Dakota": "Bismarck", "South Dakota": "Pierre",
    "Montana": "Helena", "Iowa": "Des Moines", "Connecticut": "Hartford", "Hawaii": "Honolulu",
    "Utah": "Salt Lake City", "Wyoming": "Cheyenne", "Indiana": "Indianapolis",
    "Missouri": "Jefferson City", "Virginia": "Richmond",
}
WORLD_CITY_COUNTRY = {
    "Toronto": "Canada", "Vancouver": "Canada", "Sydney": "Australia", "Melbourne": "Australia",
    "Mumbai": "India", "Bangalore": "India", "Shanghai": "China", "Osaka": "Japan", "Kyoto": "Japan",
    "Barcelona": "Spain", "Seville": "Spain", "Milan": "Italy", "Naples": "Italy", "Munich": "Germany",
    "Hamburg": "Germany", "Lyon": "France", "Marseille": "France", "Rio de Janeiro": "Brazil",
    "Salvador": "Brazil", "Istanbul": "Turkey", "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Rotterdam": "Netherlands", "Porto": "Portugal", "Krakow": "Poland", "Alexandria": "Egypt",
    "Casablanca": "Morocco", "Johannesburg": "South Africa", "Lagos": "Nigeria", "Karachi": "Pakistan",
    "Almaty": "Kazakhstan", "Novosibirsk": "Russia", "Busan": "South Korea",
    "Ho Chi Minh City": "Vietnam", "Auckland": "New Zealand", "Gothenburg": "Sweden",
    "Bergen": "Norway", "Antwerp": "Belgium", "Salzburg": "Austria", "Thessaloniki": "Greece",
    "Guadalajara": "Mexico", "Medellin": "Colombia", "Rosario": "Argentina", "Valparaiso": "Chile",
    "Cusco": "Peru", "Dubai": "the United Arab Emirates", "Jeddah": "Saudi Arabia",
    "Chiang Mai": "Thailand", "Surabaya": "Indonesia", "Mombasa": "Kenya",
}
COUNTRY_CAPITAL = {
    "Canada": "Ottawa", "Australia": "Canberra", "India": "New Delhi", "China": "Beijing",
    "Japan": "Tokyo", "Spain": "Madrid", "Italy": "Rome", "Germany": "Berlin", "France": "Paris",
    "Brazil": "Brasilia", "Turkey": "Ankara", "Switzerland": "Bern", "Netherlands": "Amsterdam",
    "Portugal": "Lisbon", "Poland": "Warsaw", "Egypt": "Cairo", "Morocco": "Rabat",
    "South Africa": "Pretoria", "Nigeria": "Abuja", "Pakistan": "Islamabad", "Kazakhstan": "Astana",
    "Russia": "Moscow", "South Korea": "Seoul", "Vietnam": "Hanoi", "New Zealand": "Wellington",
    "Sweden": "Stockholm", "Norway": "Oslo", "Belgium": "Brussels", "Austria": "Vienna",
    "Greece": "Athens", "Mexico": "Mexico City", "Colombia": "Bogota", "Argentina": "Buenos Aires",
    "Chile": "Santiago", "Peru": "Lima", "the United Arab Emirates": "Abu Dhabi",
    "Saudi Arabia": "Riyadh", "Thailand": "Bangkok", "Indonesia": "Jakarta", "Kenya": "Nairobi",
}
COUNTRY_LANGUAGE = {
    "Spain": "Spanish", "Italy": "Italian", "Germany": "German", "France": "French",
    "Brazil": "Portuguese", "Portugal": "Portuguese", "Japan": "Japanese", "China": "Chinese",
    "Turkey": "Turkish", "Netherlands": "Dutch", "Poland": "Polish", "Russia": "Russian",
    "South Korea": "Korean", "Vietnam": "Vietnamese", "Sweden": "Swedish", "Norway": "Norwegian",
    "Greece": "Greek", "Mexico": "Spanish", "Colombia": "Spanish", "Argentina": "Spanish",
    "Chile": "Spanish", "Peru": "Spanish", "Egypt": "Arabic", "Morocco": "Arabic",
    "Saudi Arabia": "Arabic", "Thailand": "Thai", "Indonesia": "Indonesian", "Austria": "German",
}
COUNTRY_CURRENCY = {
    "Japan": "yen", "China": "yuan", "India": "rupee", "Germany": "euro", "France": "euro",
    "Italy": "euro", "Spain": "euro", "Brazil": "real", "Turkey": "lira", "Switzerland": "franc",
    "Russia": "ruble", "South Korea": "won", "Mexico": "peso", "Poland": "zloty", "Sweden": "krona",
    "Norway": "krone", "Thailand": "baht", "South Africa": "rand", "Vietnam": "dong",
    "Indonesia": "rupiah", "Egypt": "pound", "Nigeria": "naira", "Pakistan": "rupee",
    "Kazakhstan": "tenge", "Australia": "dollar", "Canada": "dollar", "New Zealand": "dollar",
    "Argentina": "peso", "Colombia": "peso", "Chile": "peso", "Peru": "sol", "Saudi Arabia": "riyal",
    "the United Arab Emirates": "dirham", "Morocco": "dirham", "Kenya": "shilling",
    "Netherlands": "euro", "Portugal": "euro", "Belgium": "euro", "Austria": "euro", "Greece": "euro",
}

ANTONYMS = [  # (en, fr, zh) concept triples; group id = concept index (shared across languages)
    (("small", "big"), ("petit", "grand"), ("小", "大")),
    (("hot", "cold"), ("chaud", "froid"), ("热", "冷")),
    (("up", "down"), ("haut", "bas"), ("上", "下")),
    (("fast", "slow"), ("rapide", "lent"), ("快", "慢")),
    (("happy", "sad"), ("heureux", "triste"), ("喜", "悲")),
    (("old", "young"), ("vieux", "jeune"), ("老", "少")),
    (("good", "bad"), ("bon", "mauvais"), ("好", "坏")),
    (("open", "closed"), ("ouvert", "fermé"), ("开", "关")),
    (("rich", "poor"), ("riche", "pauvre"), ("富", "穷")),
    (("high", "low"), ("haut", "bas"), ("高", "低")),
    (("early", "late"), ("tôt", "tard"), ("早", "晚")),
    (("long", "short"), ("long", "court"), ("长", "短")),
    (("hard", "soft"), ("dur", "mou"), ("硬", "软")),
    (("full", "empty"), ("plein", "vide"), ("满", "空")),
    (("strong", "weak"), ("fort", "faible"), ("强", "弱")),
    (("clean", "dirty"), ("propre", "sale"), ("干净", "脏")),
    (("true", "false"), ("vrai", "faux"), ("真", "假")),
    (("heavy", "light"), ("lourd", "léger"), ("重", "轻")),
    (("inside", "outside"), ("dedans", "dehors"), ("内", "外")),
    (("love", "hate"), ("amour", "haine"), ("爱", "恨")),
    (("win", "lose"), ("gagner", "perdre"), ("赢", "输")),
    (("black", "white"), ("noir", "blanc"), ("黑", "白")),
    (("day", "night"), ("jour", "nuit"), ("昼", "夜")),
    (("left", "right"), ("gauche", "droite"), ("左", "右")),
    (("first", "last"), ("premier", "dernier"), ("先", "后")),
    (("buy", "sell"), ("acheter", "vendre"), ("买", "卖")),
    (("alive", "dead"), ("vivant", "mort"), ("生", "死")),
    (("near", "far"), ("près", "loin"), ("近", "远")),
    (("wide", "narrow"), ("large", "étroit"), ("宽", "窄")),
    (("friend", "enemy"), ("ami", "ennemi"), ("友", "敌")),
    (("wet", "dry"), ("mouillé", "sec"), ("湿", "干")),
    (("thick", "thin"), ("épais", "mince"), ("厚", "薄")),
    (("loud", "quiet"), ("bruyant", "silencieux"), ("吵", "静")),
    (("easy", "difficult"), ("facile", "difficile"), ("易", "难")),
    (("new", "old"), ("nouveau", "ancien"), ("新", "旧")),
    (("deep", "shallow"), ("profond", "superficiel"), ("深", "浅")),
    (("sweet", "bitter"), ("doux", "amer"), ("甜", "苦")),
    (("beautiful", "ugly"), ("beau", "laid"), ("美", "丑")),
    (("right", "wrong"), ("juste", "faux"), ("对", "错")),
    (("north", "south"), ("nord", "sud"), ("南", "北")),
]
ANTONYM_TEMPLATES = {
    "en": 'The opposite of "{w}" is "',
    "fr": 'Le contraire de "{w}" est "',
    "zh": '"{w}"的反义词是"',
}

NAMES = ["Mary", "John", "Tom", "Sarah", "James", "Anna", "David", "Lisa", "Michael", "Emma",
         "Daniel", "Laura", "Robert", "Kate", "Peter", "Alice", "Mark", "Rachel", "Paul", "Julia"]
PLACES = ["store", "park", "school", "hospital", "restaurant", "office", "station", "beach",
          "library", "garden"]
OBJECTS = ["book", "drink", "ring", "letter", "gift", "key", "ball", "cake", "phone", "flower"]
IOI_TEMPLATES = [
    "When {A} and {B} went to the {P}, {B} gave a {O} to",
    "Then, {A} and {B} were working at the {P}. {B} decided to give a {O} to",
    "After {A} and {B} arrived at the {P}, {B} handed a {O} to",
]
ACRO_WORDS = ["International", "National", "Advanced", "Digital", "Global", "Central", "Federal",
              "Strategic", "Applied", "Research", "Security", "Science", "Energy", "Health",
              "Data", "Systems", "Policy", "Analytics", "Development", "Technology", "Network",
              "Institute", "Group", "Council", "Agency", "Association", "Foundation", "Center",
              "Office", "Union", "Marine", "Quantum", "Urban", "Kinetic", "Optical", "Logistics"]


# ------------------------------------------------------------------ generators
def _twohop():
    out = []
    for city, state in US_CITY_STATE.items():
        cap = STATE_CAPITAL[state]
        if cap == city:
            continue
        out.append(dict(prompt=f"Fact: the capital of the state containing {city} is",
                        answer=f" {cap}", group=f"city:{city}", bridge=state))
    for city, country in WORLD_CITY_COUNTRY.items():
        if country in COUNTRY_CAPITAL and COUNTRY_CAPITAL[country] != city:
            out.append(dict(prompt=f"Fact: the capital of the country containing {city} is",
                            answer=f" {COUNTRY_CAPITAL[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_LANGUAGE:
            out.append(dict(prompt=f"Fact: the official language of the country where {city} is located is",
                            answer=f" {COUNTRY_LANGUAGE[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_CURRENCY:
            out.append(dict(prompt=f"Fact: the currency of the country containing {city} is the",
                            answer=f" {COUNTRY_CURRENCY[country]}", group=f"city:{city}", bridge=country))
    ext = os.environ.get("RC_TWOHOP_CSV")
    if ext and os.path.exists(ext):
        with open(ext, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                out.append(dict(prompt=row["prompt"], answer=row.get("answer"),
                                group=row.get("group") or f"ext:{i}", bridge=None))
    return out


def _singlehop():
    out = []
    for state, cap in STATE_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of the state of {state} is", answer=f" {cap}",
                        group=f"ent:{state}"))
    for country, cap in COUNTRY_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of {country} is", answer=f" {cap}", group=f"ent:{country}"))
    for country, lang in COUNTRY_LANGUAGE.items():
        out.append(dict(prompt=f"Fact: the official language of {country} is", answer=f" {lang}",
                        group=f"ent:{country}"))
    return out


def _add(rng):
    out = []
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    rng.shuffle(pairs)
    for a, b in pairs[:2000]:
        out.append(dict(prompt=f"Calc: {a}+{b}=", answer=str(a + b), group=f"a{a // 10}b{b // 10}"))
    return out


def _antonym():
    out = []
    for gi, triple in enumerate(ANTONYMS):
        for lang, (w, a) in zip(("en", "fr", "zh"), triple):
            out.append(dict(prompt=ANTONYM_TEMPLATES[lang].format(w=w), answer=a, group=f"concept:{gi}",
                            lang=lang))
    return out


def _ioi(rng):
    out = []
    for ti, t in enumerate(IOI_TEMPLATES):
        for _ in range(120):
            A, B = rng.sample(NAMES, 2)
            P, O = rng.choice(PLACES), rng.choice(OBJECTS)
            out.append(dict(prompt=t.format(A=A, B=B, P=P, O=O), answer=f" {A}", group=f"tmpl:{ti}:{A}"))
    return out


def _acronym(rng):
    out = []
    for _ in range(600):
        ws = rng.sample(ACRO_WORDS, 4)
        if len({w[0] for w in ws}) < 2:
            continue
        given = "".join(w[0] for w in ws[:3])
        out.append(dict(prompt=f"The {' '.join(ws)} ({given}", answer=ws[3][0], group=f"last:{ws[3]}"))
    return out


def generate_prompts(cfg: dict) -> list[dict]:
    rng = random.Random(cfg.get("seed", 0))
    gens = dict(twohop=_twohop, singlehop=_singlehop, add=lambda: _add(rng), antonym=_antonym,
                ioi=lambda: _ioi(rng), acronym=lambda: _acronym(rng))
    tasks = list(cfg["tasks"]) + [t for t in cfg.get("extra_tasks", []) if t not in cfg["tasks"]]
    out = []
    for task in tasks:
        items = gens[task]()
        # dedupe on prompt text, then sample
        seen, uniq = set(), []
        for it in items:
            if it["prompt"] not in seen:
                seen.add(it["prompt"])
                uniq.append(it)
        rng.shuffle(uniq)
        if task == "antonym":  # keep languages balanced
            by_lang = {}
            for it in uniq:
                by_lang.setdefault(it["lang"], []).append(it)
            per = max(1, cfg["n_behavior_per_task"] // len(by_lang))
            uniq = [it for lang in sorted(by_lang) for it in by_lang[lang][:per]]
        uniq = uniq[: cfg["n_behavior_per_task"]]
        for i, it in enumerate(uniq):
            it.setdefault("lang", "en")
            it["task"] = task
            it["id"] = f"{task}-{i:04d}"
            out.append(it)
    return out


def save_prompts(prompts: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def load_prompts(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
''',
# ============================== rashomon_circuits/quant.py ==============================
'rashomon_circuits/quant.py': r'''"""Weight-only quantization, simulated as quantize -> dequantize on TransformerLens weights.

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
''',
# ============================== rashomon_circuits/run.py ==============================
'rashomon_circuits/run.py': r'''"""Orchestrator.

    python -m rashomon_circuits.run --preset course --out /kaggle/working/rc_out [--gpus 2]

Stages: prompts -> behavior -> select -> graphs -> interventions -> controls (FVU, adaptation,
kernel check) -> analysis. Each GPU stage launches one worker per GPU (CUDA_VISIBLE_DEVICES pinned),
balances jobs by estimated cost, streams worker logs, and waits. Everything is resumable: rerun the
same command and finished work is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

from .config import graph_round_ids, load_config, make_config, paths, save_config
from .prompts import generate_prompts, load_prompts, save_prompts

STAGES = ["behavior", "select", "graphs", "interventions", "controls", "analysis"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return len([l for l in out.splitlines() if l.startswith("GPU")])
    except Exception:
        return 0


# ------------------------------------------------------------------ job assignment
def assign(jobs: list[tuple[str, float]], n_workers: int, last: set = frozenset()) -> list[list[str]]:
    """greedy longest-processing-time; jobs in `last` are appended at the end of their worker list."""
    bins = [[0.0, []] for _ in range(max(1, n_workers))]
    for name, cost in sorted(jobs, key=lambda x: -x[1]):
        b = min(bins, key=lambda b: b[0])
        b[0] += cost
        b[1].append(name)
    out = []
    for _, names in bins:
        out.append([n for n in names if n not in last] + [n for n in names if n in last])
    return [o for o in out if o]


def assign_rounds(round_jobs: list[list[tuple[str, float]]], n_workers: int, first: set = frozenset()) -> list[list[str]]:
    """LPT within each round, carrying worker loads across rounds, so every worker finishes round r before
    round r+1. Inside a round, jobs of variants in `first` (the FP32 noise floor) run first: the deadline never
    removes a floor before the quantized variants it is compared with."""
    loads = [0.0] * max(1, n_workers)
    lists = [[] for _ in loads]
    for jobs in round_jobs:
        add = [[] for _ in loads]
        for name, c in sorted(jobs, key=lambda x: -x[1]):
            w = min(range(len(loads)), key=lambda i: loads[i])
            loads[w] += c
            add[w].append(name)
        for w, names in enumerate(add):
            lists[w] += sorted(names, key=lambda n: n.split("#")[0] not in first)
    return [lst for lst in lists if lst]


def launch(out_dir, stage, worker_jobs, deadline, gpu_ids, P):
    procs = []
    pos = defaultdict(int)
    for wi, jobs in enumerate(worker_jobs):
        lf = os.path.join(P["logs"], f"{stage}_w{wi}.log")
        pos[wi] = os.path.getsize(lf) if os.path.exists(lf) else 0   # only stream this run's lines
        env = dict(os.environ)
        if gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[wi % len(gpu_ids)])
        env["PYTHONUNBUFFERED"] = "1"
        logf = os.path.join(P["logs"], f"{stage}_w{wi}.log")
        fh = open(logf, "a", encoding="utf-8")
        cmd = [sys.executable, "-m", "rashomon_circuits.worker", "--out", out_dir, "--stage", stage,
               "--jobs", ",".join(jobs), "--deadline", str(deadline)]
        say(f"[{stage}] worker {wi} (gpu {env.get('CUDA_VISIBLE_DEVICES', 'cpu')}): {', '.join(jobs)}")
        procs.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), logf, fh))
        time.sleep(3)
    while True:
        alive = False
        for wi, (p, logf, _) in enumerate(procs):
            try:
                with open(logf, encoding="utf-8", errors="replace") as f:
                    f.seek(pos[wi])
                    chunk = f.read()
                    pos[wi] = f.tell()
                for line in chunk.splitlines():
                    if line.strip() and ("Warning" not in line and "warn(" not in line):
                        print(f"  [w{wi}] {line}", flush=True)
            except FileNotFoundError:
                pass
            if p.poll() is None:
                alive = True
        if not alive:
            break
        time.sleep(5)
    codes = [p.returncode for p, _, fh in procs]
    for _, _, fh in procs:
        fh.close()
    if any(codes):
        say(f"[{stage}] WARNING: worker exit codes {codes} (see {P['logs']}); continuing with what finished")
    return codes


# ------------------------------------------------------------------ selection (CPU)
def select(cfg, P):
    prompts = {p["id"]: p for p in load_prompts(P["prompts"])}
    beh = {}
    for f in os.listdir(P["behavior"]):
        if f.endswith(".json"):
            d = json.load(open(os.path.join(P["behavior"], f)))
            beh[d["variant"]] = {r["id"]: r for r in d["rows"]}
    if "base" not in beh:
        raise RuntimeError("behavior/base.json missing - behavior stage failed")
    base = beh["base"]
    ids = [i for i in prompts if i in base]
    rates = {v: float(sum(beh[v][i]["top1"] == base[i]["top1"] for i in ids) / max(1, len(ids)))
             for v in beh}
    dropped = [v for v in beh if v != "base" and rates[v] < cfg["min_agree_rate"]]
    core = [v for v in cfg["variants_main"] if v in beh and v not in dropped
            and cfg["variants"][v]["role"] != "fragile"]
    agree = [i for i in ids if all(beh[v][i]["top1"] == base[i]["top1"] for v in core)]
    flip_vars = [v for v in cfg["flip_variants"] if v in beh and v not in dropped]
    flips = [i for i in ids if any(beh[v][i]["top1"] != base[i]["top1"] for v in flip_vars)]

    def pick(pool, n, per_task=True):
        by_task = defaultdict(list)
        for i in pool:
            by_task[prompts[i]["task"]].append(i)
        chosen = []
        for task, lst in by_task.items():
            if cfg["prefer_correct"]:
                lst = sorted(lst, key=lambda i: (-base[i]["correct"], -base[i]["top1_lp"]))
            # round-robin over groups -> entity diversity
            groups = defaultdict(list)
            for i in lst:
                groups[prompts[i]["group"]].append(i)
            order, k = [], 0
            while len(order) < len(lst):
                for g in list(groups):
                    if k < len(groups[g]):
                        order.append(groups[g][k])
                k += 1
            chosen.append(order[:n] if per_task else order)
        # interleave tasks so partial runs stay balanced
        out = []
        for k in range(max((len(c) for c in chosen), default=0)):
            for c in chosen:
                if k < len(c):
                    out.append(c[k])
        return out if per_task else out[:n]

    main = pick(agree, cfg["n_agree_per_task"])
    dallas = [i for i in main if "Dallas" in prompts[i]["prompt"]]
    if dallas:
        main.remove(dallas[0])
        main.insert(0, dallas[0])
    flip = pick([i for i in flips if i not in main], cfg["n_flip_total"], per_task=False)
    by_task = defaultdict(list)
    for i in main:
        by_task[prompts[i]["task"]].append(i)
    ablation = [i for t in by_task for i in by_task[t][: cfg["n_ablation_per_task"]]]
    adapt = [i for t in by_task for i in by_task[t][: cfg["n_adapt_per_task"]]]
    sel = dict(
        agree_rates=rates, dropped=dropped, core_variants=core, n_agree_pool=len(agree), n_flip_pool=len(flips),
        main=main, flip=flip, ablation=ablation, adapt=adapt, examples=main[: cfg["export_examples"]],
        base_top={i: dict(top1=base[i]["top1"], top2=base[i]["top2"], correct=base[i]["correct"]) for i in ids},
    )
    json.dump(sel, open(P["selection"], "w"), indent=1)
    say(f"[select] agreement rates: " + ", ".join(f"{v}={r:.3f}" for v, r in sorted(rates.items())))
    if dropped:
        say(f"[select] dropped (agreement < {cfg['min_agree_rate']}): {dropped}")
    say(f"[select] agree pool {len(agree)}, flip pool {len(flips)} -> traced main {len(main)}, flip {len(flip)}, "
        f"ablation {len(ablation)}, adapt {len(adapt)}")
    return sel


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="course")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=-1, help="-1 = all visible GPUs")
    ap.add_argument("--workers", type=int, default=0, help="CPU only: number of parallel workers")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--overrides", default="{}", help="JSON dict of config overrides")
    ap.add_argument("--fresh-config", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "config.json")) and not a.fresh_config:
        cfg = load_config(out)
        ov = json.loads(a.overrides)
        if ov:
            cfg.update(ov)
            save_config(cfg, out)
        say(f"[run] resuming with existing config (preset {cfg['preset']})")
    else:
        cfg = make_config(a.preset, json.loads(a.overrides))
        save_config(cfg, out)
    P = paths(out)
    stale = os.path.join(P["logs"], "model_load.lock")      # e.g. copied in via RESUME_FROM
    if os.path.exists(stale):
        os.remove(stale)
    deadline = t_start + cfg["total_hours"] * 3600
    graph_deadline = deadline - cfg["reserve_hours_after_graphs"] * 3600
    ng = n_gpus() if a.gpus < 0 else a.gpus
    gpu_ids = list(range(ng))
    n_workers = ng if ng > 0 else max(1, a.workers)
    say(f"[run] preset={cfg['preset']} out={out} gpus={ng} workers={n_workers} "
        f"deadline in {cfg['total_hours']:.1f}h")
    if not os.path.exists(P["prompts"]):
        ps = generate_prompts(cfg)
        save_prompts(ps, P["prompts"])
        say(f"[run] wrote {len(ps)} prompts")
    stages = a.stages.split(",")
    V = cfg["variants"]
    allv = list(dict.fromkeys(cfg["variants_main"] + cfg["variants_ablation"]))

    def cost(v, base_cost):
        k = V[v]["kind"]
        return base_cost * (3 if k == "hiprec" else 1) + (base_cost * 0.5 if k == "gptq" else 0)

    if "behavior" in stages:
        jobs = [(v, cost(v, 1.0)) for v in allv]
        launch(out, "behavior", assign(jobs, n_workers, last={v for v in allv if V[v]["kind"] == "hiprec"}),
               deadline, gpu_ids, P)
    if "select" in stages or not os.path.exists(P["selection"]):
        sel = select(cfg, P)
    else:
        sel = json.load(open(P["selection"]))
    dropped = set(sel.get("dropped", []))
    if "graphs" in stages:
        R = max(1, int(cfg.get("graph_rounds", 1)))
        rounds = []
        for r in range(R):
            jobs = []
            for v in allv:
                if v in dropped:
                    continue
                n = len(graph_round_ids(sel, cfg, v, r, R))
                if n:
                    jobs.append((f"{v}#{r}/{R}", cost(v, n)))
            rounds.append(jobs)
        launch(out, "graphs", assign_rounds(rounds, n_workers, first={v for v in allv if V[v]["kind"] == "hiprec"}),
               graph_deadline, gpu_ids, P)
    if "interventions" in stages:
        ivars = [v for v in cfg["variants_main"] if V[v]["kind"] != "hiprec" and v not in dropped]
        if cfg.get("intervention_variants"):          # small H3: base + a few variants only
            ivars = [v for v in ivars if v == "base" or v in cfg["intervention_variants"]]
        launch(out, "interventions", assign([(v, cost(v, 1)) for v in ivars], n_workers), deadline, gpu_ids, P)
    if "controls" in stages:
        jobs = [(f"fvu:{v}", 1.0) for v in allv if V[v]["kind"] != "hiprec" and v not in dropped]
        jobs += [(f"adapt:{v}", 12.0) for v in cfg["adapt_variants"]]
        if cfg.get("kernel_check") and ng > 0:
            jobs.append(("kernel", 4.0))
        # FVU first (shares the frozen model), then adaptation (the model-vs-transcoder decomposition is a
        # primary result), then the kernel spot check last (runs only if time is left)
        wj = assign(jobs, n_workers)
        wj = [sorted(w, key=lambda j: (j.startswith("kernel"), j.startswith("adapt"))) for w in wj]
        launch(out, "controls", wj, deadline, gpu_ids, P)
    if "analysis" in stages:
        say("[run] analysis")
        r = subprocess.run([sys.executable, "-m", "rashomon_circuits.analysis", "--out", out],
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if r.returncode:
            say("[run] analysis FAILED (see traceback above)")
    say(f"[run] finished in {(time.time() - t_start) / 3600:.2f} h; results in {P['results']}")


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/stats.py ==============================
'rashomon_circuits/stats.py': r'''"""Statistics: paired bootstrap CIs, sign-flip permutation tests, Holm correction, Spearman with
bootstrap CI, mixed-effects regression (prompt random intercept), grouped-CV logistic AUROC, power."""
from __future__ import annotations

import math
import warnings

import numpy as np


def bootstrap_ci(x, stat=np.median, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.apply_along_axis(stat, 1, x[idx]) if stat not in (np.mean, np.median) else \
        (x[idx].mean(1) if stat is np.mean else np.median(x[idx], axis=1))
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def bootstrap_fn_ci(n, fn, n_boot=10000, alpha=0.05, seed=0):
    """CI for an arbitrary statistic of resampled prompt indices: fn(idx) -> float."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, size=n)) for _ in range(n_boot)], float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    return float(point), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def perm_test_paired(a, b, n_perm=10000, seed=0, alternative="greater"):
    """H0: E[a-b] = 0; sign-flip permutation on paired differences. Returns (mean diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    if len(d) == 0:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(1)
    if alternative == "greater":
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    elif alternative == "less":
        p = (1 + np.sum(null <= obs)) / (n_perm + 1)
    else:
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
    return float(obs), float(p)


def holm(pvals: dict) -> dict:
    items = [(k, v) for k, v in pvals.items() if v == v]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, v in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def spearman_ci(x, y, n_boot=10000, seed=0):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
    x, y = x[m], y[m]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return dict(rho=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=int(len(x)))
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(min(n_boot, 2000)):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return dict(rho=float(rho), lo=float(np.nanquantile(bs, 0.025)) if bs else float("nan"),
                hi=float(np.nanquantile(bs, 0.975)) if bs else float("nan"), p=float(p), n=int(len(x)))


def mixed_effects(df, y, x, group):
    """y ~ x + (1 | group). Returns slope, se, p (statsmodels MixedLM); falls back to OLS cluster SE."""
    d = df[[y, x, group]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 8 or d[group].nunique() < 3:
        return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method="none")
    try:
        import statsmodels.formula.api as smf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f"{y} ~ {x}", d, groups=d[group]).fit(reml=True, method="lbfgs")
        return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="mixedlm")
    except Exception:
        try:
            import statsmodels.formula.api as smf
            r = smf.ols(f"{y} ~ {x}", d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="ols-cluster")
        except Exception as e:
            return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method=f"failed:{e}")


def mixed_effects_adjusted(df, y, x, covs, group):
    """y ~ x + covs + (1 | group): slope of x after controlling for covariates (e.g. FVU, KL)."""
    covs = [c for c in covs if c in df and df[c].notna().sum() > 0 and df[c].nunique() > 1]
    d = df[[y, x, group] + covs].replace([np.inf, -np.inf], np.nan).dropna()
    nan = dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), covariates=",".join(covs))
    if len(d) < 8 + len(covs) or d[group].nunique() < 3:
        return dict(nan, method="none")
    f = f"{y} ~ {x}" + "".join(f" + {c}" for c in covs)
    import statsmodels.formula.api as smf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f, d, groups=d[group]).fit(reml=True, method="lbfgs")
        meth = "mixedlm"
    except Exception:
        try:
            r = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            meth = "ols-cluster"
        except Exception as e:
            return dict(nan, method=f"failed:{e}")
    return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)),
                covariates=",".join(covs), method=meth)


def trend_test(D, order, n_perm=10000, seed=0):
    """Paired monotone-trend test. D: [prompts x conditions] with columns in the hypothesised increasing order.
    Per prompt, Kendall tau between condition rank and value; sign-flip permutation test that mean tau > 0
    (a Page-style test that uses every prompt as its own control)."""
    from scipy.stats import kendalltau
    D = np.asarray(D, float)
    D = D[~np.isnan(D).any(axis=1)]
    if len(D) < 3 or D.shape[1] < 2:
        return dict(n=int(len(D)), mean_tau=float("nan"), p=float("nan"))
    taus = []
    for row in D:
        t = kendalltau(np.arange(D.shape[1]), row).statistic if np.ptp(row) > 0 else 0.0
        taus.append(0.0 if t != t else t)
    taus = np.array(taus)
    m, p = perm_test_paired(taus, np.zeros_like(taus), n_perm, seed)
    return dict(n=int(len(D)), mean_tau=float(m), p=float(p), order=list(order))


def grouped_cv_auroc(X, y, groups, folds=5, seed=0):
    """Logistic regression, GroupKFold (no prompt group in both train and test). Returns AUROC,
    out-of-fold scores (for the ROC curve), and a bootstrap CI over rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    if len(np.unique(y)) < 2 or len(y) < 6:
        return dict(auroc=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(y)),
                    n_pos=int(y.sum()), scores=None)
    k = max(2, min(folds, len(np.unique(groups))))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], oof[i]))
    return dict(auroc=float(auc), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                n=int(len(y)), n_pos=int(y.sum()), scores=oof)


def raw_auroc(score, y):
    from sklearn.metrics import roc_auc_score
    score, y = np.asarray(score, float), np.asarray(y, int)
    m = ~np.isnan(score)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], score[m]))


def power_paired_proportions(n=200, diff=0.10, discordant=0.30, alpha=0.05):
    """Approximate power of McNemar's test for a difference `diff` between two paired proportions
    with total discordance `discordant` (Connor 1987 normal approximation)."""
    from scipy.stats import norm
    pd_, psi = discordant, diff
    if psi >= pd_:
        return 1.0
    za = norm.ppf(1 - alpha / 2)
    num = math.sqrt(n * psi ** 2) - za * math.sqrt(pd_)
    den = math.sqrt(pd_ - psi ** 2)
    return float(norm.cdf(num / den))
''',
# ============================== rashomon_circuits/worker.py ==============================
'rashomon_circuits/worker.py': r'''"""Worker process: ``python -m rashomon_circuits.worker --out OUT --stage STAGE --jobs a,b,c [--deadline T]``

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
''',
# ============================== tests/test_units.py ==============================
'tests/test_units.py': r'''"""Unit tests for the numerical core (CPU, no model downloads).   python -m pytest tests -q"""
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
''',
}
for rel, content in FILES.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
print(f"wrote {len(FILES)} files to {SRC}")
sys.path.insert(0, SRC)

# ---------------------------------------------------------------- GPU check
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv", check=False)
import torch
NGPU = torch.cuda.device_count()
print(f"torch {torch.__version__}, CUDA GPUs visible: {NGPU}, bf16 supported: "
      f"{torch.cuda.is_bf16_supported() if NGPU else '-'}")
assert NGPU >= 1, "No GPU: set Accelerator = GPU T4 x2 in the notebook settings."
if NGPU < 2:
    print("WARNING: only one GPU visible; the run will use a single worker (about 2x slower).")

# ---------------------------------------------------------------- 4. unit tests
assert stream([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]) == 0, "unit tests failed"

# ---------------------------------------------------------------- resume
if RESUME_FROM and os.path.exists(RESUME_FROM) and not os.path.exists(OUT):
    shutil.copytree(RESUME_FROM, OUT)
    print("resumed from", RESUME_FROM)

# ---------------------------------------------------------------- 5. smoke run on real Gemma
def check_outputs(out):
    need = ["behavior/base.json", "selection.json", "graphs/base", "interventions/base", "fvu/base.json",
            "results/report.md", "results/summary.json"]
    missing = [n for n in need if not os.path.exists(os.path.join(out, n))]
    errs = []
    for lf in glob.glob(os.path.join(out, "logs", "*.log")):
        txt = open(lf, errors="replace").read()
        if "FAILED" in txt:
            errs.append(os.path.basename(lf))
    return missing, errs

smoke_secs = 0.0
if RUN_SMOKE_FIRST and PRESET != "kaggle_smoke" and not os.path.exists(os.path.join(OUT, "config.json")):
    ts = time.time()
    code = stream([sys.executable, "-m", "rashomon_circuits.run", "--preset", "kaggle_smoke", "--out", SMOKE_OUT,
                   "--overrides", json.dumps({k: v for k, v in OVERRIDES.items() if k in ("dtype",)})])
    smoke_secs = time.time() - ts
    missing, errs = check_outputs(SMOKE_OUT)
    print(f"\nSMOKE RUN finished in {smoke_secs/60:.1f} min; exit={code}; missing={missing}; logs with failures={errs}")
    if missing:
        raise RuntimeError("Smoke run is missing outputs; read the logs in " + os.path.join(SMOKE_OUT, "logs"))
    if errs:
        print("Some smoke jobs failed (see logs above). The main run continues; failed parts are reported as notes.")
    # dtype check: the BF16 reference must really be BF16 (T4 = sm_75 has no native BF16; PyTorch emulates it)
    for f in sorted(glob.glob(os.path.join(SMOKE_OUT, "logs", "dtype_check_*.json"))):
        d = json.load(open(f))
        print(f"dtype check {os.path.basename(f)}: requested {d['requested']}, observed {sorted(set(d['observed'].values()))}, "
              f"GPU {d.get('gpu')} cc {d.get('compute_capability')} native_bf16={d.get('native_bf16')} "
              f"matmul -> {d.get('matmul_out_dtype')}")
    shutil.rmtree(os.environ["RC_CACHE"], ignore_errors=True)   # smoke GPTQ weights (different calibration size)

# ---------------------------------------------------------------- auto-size the main run from the benchmark
sys.path.insert(0, SRC)
from rashomon_circuits.config import make_config
cfg = make_config(PRESET, OVERRIDES)
hours_left = SESSION_HOURS - (time.time() - T0) / 3600
ov = dict(OVERRIDES)
ov["total_hours"] = max(0.5, hours_left - 0.25)
tfiles = glob.glob(os.path.join(SMOKE_OUT, "timing", "graphs_*.json"))
if AUTO_SCALE and tfiles and PRESET == "course" and not os.path.exists(os.path.join(OUT, "config.json")):
    # seconds per BF16-path graph at 1024 nodes (FP32 and adapted-transcoder graphs excluded; FP32 is weighted 3x below)
    tf = [f for f in tfiles if "fp32" not in os.path.basename(f) and "+adapt" not in os.path.basename(f)] or tfiles
    ts_ = [json.load(open(f)) for f in tf]
    sec = sum(t["mean"] * t["n"] for t in ts_) / max(1, sum(t["n"] for t in ts_))
    sec_full = sec * cfg["max_feature_nodes"] / 1024 * 1.1          # projected at the main run's node budget
    # ---- what survives, decided by projected seconds per graph (decided before seeing any result) ----
    #   < 40 s : everything
    #   40-90 s: drop the 3-bit variants and the flip set (H4)
    #   > 90 s : also only base+INT4-RTN adaptation, interventions (H3) on INT4-RTN + GPTQ-4 only, 2048 nodes
    tier = "full" if sec_full < 40 else ("medium" if sec_full <= 90 else "minimal")
    if tier != "full":
        frag = [v for v in cfg["variants_main"] if cfg["variants"][v]["role"] == "fragile"]
        ov["variants_main"] = [v for v in cfg["variants_main"] if v not in frag]
        ov["flip_variants"], ov["n_flip_total"] = [], 0
    if tier == "minimal":
        ov["adapt_variants"] = ["base", "int4_rtn"]
        ov["intervention_variants"] = ["int4_rtn", "gptq4"]
        ov["max_feature_nodes"] = min(cfg["max_feature_nodes"], 2048)
    cfg = make_config(PRESET, ov)
    print(f"benchmark: {sec:.1f}s/graph at 1024 nodes -> ~{sec_full:.0f}s at {make_config(PRESET, OVERRIDES)['max_feature_nodes']} "
          f"nodes -> tier '{tier}'" + (f" (dropped 3-bit variants + H4 flips{'; small H3, one adaptation variant, 2048 nodes' if tier == 'minimal' else ''})" if tier != "full" else ""))
    n_main = len(cfg["variants_main"]) + 2          # fp32 counts ~3x
    n_tasks = len(cfg["tasks"]) + len(cfg["extra_tasks"])
    def n_graphs(k):
        return (k * n_tasks * n_main + cfg["n_flip_total"] * (len(cfg["flip_variants"]) + 1)
                + cfg["n_ablation_per_task"] * n_tasks * (len(cfg["variants_ablation"]) + 1)
                + cfg["n_adapt_per_task"] * n_tasks * len(cfg["adapt_variants"]))
    graph_hours = ov["total_hours"] - cfg["reserve_hours_after_graphs"]
    k = cfg["n_agree_per_task"]
    nodes = cfg["max_feature_nodes"]
    def hours(k, nodes):
        return n_graphs(k) * sec * nodes / 1024 * 1.1 / max(1, NGPU) / 3600
    # then, if still too long: prompts down to 12/task, halve the node budget (down to 1024), prompts down to 6
    while k > 12 and hours(k, nodes) > graph_hours:
        k -= 2
    while nodes > 1024 and hours(k, nodes) > graph_hours:
        nodes //= 2
    while k > 6 and hours(k, nodes) > graph_hours:
        k -= 2
    est = hours(k, nodes)
    print(f"auto-scale: n_agree_per_task {cfg['n_agree_per_task']} -> {k}, max_feature_nodes "
          f"{cfg['max_feature_nodes']} -> {nodes}; estimated graph stage {est:.1f} h of {graph_hours:.1f} h"
          + ("  (STILL OVER BUDGET: prompt-major scheduling keeps every variant on the same prompts; resume in a new"
             " session with RESUME_FROM to finish)" if est > graph_hours else ""))
    if k != cfg["n_agree_per_task"]:
        ov["n_agree_per_task"] = k
        if cfg["n_flip_total"]:
            ov["n_flip_total"] = max(10, int(cfg["n_flip_total"] * k / cfg["n_agree_per_task"]))
    if nodes != cfg["max_feature_nodes"]:
        ov["max_feature_nodes"] = nodes
    json.dump(dict(sec_per_graph_1024=sec, projected_sec=sec_full, tier=tier, overrides=ov),
              open(os.path.join(os.path.dirname(OUT), "autoscale_decision.json"), "w"), indent=1)

# ---------------------------------------------------------------- 6. main run (resumable)
code = stream([sys.executable, "-m", "rashomon_circuits.run", "--preset", PRESET, "--out", OUT,
               "--overrides", json.dumps(ov)])
missing, errs = check_outputs(OUT)
print(f"\nMAIN RUN exit={code}; missing={missing}; logs with failures={errs}")

# ---------------------------------------------------------------- 7. show results
from IPython.display import Markdown, Image, display
rep = os.path.join(OUT, "results", "report.md")
if os.path.exists(rep):
    display(Markdown(open(rep, encoding="utf-8").read()))
for png in sorted(glob.glob(os.path.join(OUT, "results", "figs", "*.png"))):
    print(os.path.basename(png))
    display(Image(filename=png))

# ---------------------------------------------------------------- 8. package for download
zip_base = "/kaggle/working/rashomon_results"
tmp = "/kaggle/working/_rc_zip"
shutil.rmtree(tmp, ignore_errors=True)
for sub in ("results", "graph_json", "logs", "behavior", "fvu", "adapt", "kernel_check", "timing"):
    if os.path.exists(os.path.join(OUT, sub)):
        shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
for f in ("config.json", "selection.json", "prompts.jsonl"):
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(OUT, f), tmp)
for f in (os.path.join(os.path.dirname(OUT), "autoscale_decision.json"), os.path.join(SMOKE_OUT, "results", "report.md")):
    if os.path.exists(f):
        shutil.copy(f, os.path.join(tmp, "smoke_report.md" if f.endswith("report.md") else os.path.basename(f)))
shutil.make_archive(zip_base, "zip", tmp)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\nDone in {(time.time() - T0)/3600:.2f} h. Download {zip_base}.zip (Output panel). "
      f"The full run directory {OUT} (incl. graph summaries) is kept in /kaggle/working for resuming.")
