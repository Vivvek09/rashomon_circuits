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
FILES = __FILES__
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
