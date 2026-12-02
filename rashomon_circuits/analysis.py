"""All analyses, tables, figures and the auto-written report.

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
