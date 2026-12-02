"""Orchestrator.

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
