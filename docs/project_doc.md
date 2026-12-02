# Rashomon Circuits — Codebase, Implementation & Results

> Exported from the living project doc (https://claude.ai/artifact/4wMLzaqjGShfQogQriH2Vo) on 2026-12-02. The live doc is the source of truth; this copy is refreshed on each push. The pipeline diagram is in the live doc.

## Status at a glance

The pipeline is fully built and tested end to end on CPU, but the real Gemma-2-2B run on Kaggle has not been executed yet, so there are no scientific results so far.

| Area | State | Evidence |
| --- | --- | --- |
| Code (14 modules, ~3,800 lines) | Built | `rashomon_circuits/` package |
| Unit tests | 10 / 10 pass | `tests/test_units.py` |
| CPU smoke run, all stages | 0 failed jobs; 12 figures F0–F11, 27 tables | GPT-2 + random transcoders (format check only) |
| BF16-weights path on CPU | All stages pass | Same dtype set-up Gemma uses on the T4 |
| dtype check | Verified for FP32 and FP64 (CPU) | `logs/dtype_check_*.json` |
| Kaggle single cell | Rebuilt, 4,286 lines, 16 embedded files | `rashomon_circuits/kaggle_cell.py` |
| Real Gemma-2-2B run (2× T4) | **Not run yet** | The next step |

The headline numbers (H1–H4, model vs lens) will exist only after the Kaggle run; this doc is updated when they do.

## Research question and hypotheses

When a weight-quantized Gemma-2-2B gives the same top-1 answer as BF16, does the mechanism behind that answer change, and how much of any change is the model versus the BF16-trained transcoders fitting it worse? Quantization is simulated: each weight matrix is quantized, then dequantized back into the BF16 model.

The pass/fail thresholds below were fixed before the main run and are hard-coded in `analysis.py`, which applies them mechanically.

| ID | Hypothesis | Test | Supported if |
| --- | --- | --- | --- |
| H1 | Graphs of agreeing INT4/NF4 variants differ beyond the matched-norm noise floor | Fraction of prompts with d_E > δ0(N3); paired permutation test vs N3, Holm-corrected | ≥ 30% of prompts exceed δ0(N3) |
| H1 control | INT8 stays inside the floor | Same as H1 | < 30% exceed δ0 |
| H2 | Divergence grows as bits shrink; GPTQ < RTN | On prompts where every compared variant agrees: per-prompt Kendall-τ trend test; paired GPTQ-vs-RTN test | Trend p < 0.05 with τ > 0; GPTQ median ≤ RTN with p < 0.05 |
| H3 | Interventions chosen on BF16 transfer worse where the graph changed more | Spearman ρ(T, d_E); mixed model per prompt; same slope adjusted for KL, ΔFVU, Δε | ρ < −0.3 and CI upper bound < 0 |
| H4 | Error-mass change Δε predicts answer flips | Grouped-CV logistic AUROC vs output-only baselines [KL, BF16 margin] | AUROC > 0.65 (refuted if ≤ 0.55); "adds signal" if + Δε beats the baseline by > 0.02 |
| Model vs lens | Part of the graph change survives transcoders re-fitted to each model | 2×2 design per adapted variant (INT4-RTN, GPTQ-4) | Adapted median d_E > δ0 → "change persists" |

## Key terms

| Term | Meaning |
| --- | --- |
| Transcoder (PLT) | Sparse dictionary that replaces one MLP layer with interpretable features; we use the public Gemma Scope per-layer transcoders, trained on BF16 Gemma-2-2B. |
| Attribution graph | circuit-tracer output for one prompt: tokens, active features at (layer, position), error nodes and the output logit, joined by direct linear effects; pruned to the most influential nodes and edges. |
| Frozen basis | Every variant is read through the same BF16 transcoders, so feature IDs match across graphs; this also mixes model change with transcoder misfit. |
| d_E, d_V, d_w | 1 − Jaccard overlap of edges (d_E), feature nodes (d_V), or weighted edges (d_w). 0 = identical, 1 = disjoint. |
| ε, Δε | Error-node mass (share of influence through error nodes) and its change from BF16 to the variant. |
| τ_n, τ_e | Node and edge pruning thresholds; default (0.8, 0.98), grid {0.7, 0.8, 0.9} × {0.95, 0.98}. |
| δ0 | 95th percentile of d_E under a noise floor. |
| N1 | Re-pruning floor: the BF16 graph against itself at other thresholds. |
| N2 | Compute floor: the same BF16 weights in an FP32 forward pass (sanity check). |
| N3 (primary) | Matched-norm floor: Gaussian perturbations (3 seeds) and shuffled real INT4 error, each with the INT4 error's Frobenius norm per matrix. |
| Rashomon set | Variants within ε validation loss of BF16; ambiguity α(δ) and explanation multiplicity M measure graph disagreement across it. |
| FVU | Fraction of variance a transcoder fails to explain, per layer and variant. |
| Transfer ratio T | Effect of a BF16-chosen intervention on the variant ÷ its effect on BF16; computed where \|Δ_BF16\| > 0.1, clipped to ±3. |
| Positive control | d_E between BF16 graphs of two different same-task prompts: the scale of a genuinely different circuit. |

## Codebase layout

The project is one Python package (`rashomon_circuits/`, 3,869 lines) plus tests and a builder that packs everything into a single Kaggle cell.

| File | Lines | What it does |
| --- | --- | --- |
| `config.py` | 303 | Presets (cpu_smoke, kaggle_smoke, course, full, llama_course, qwen3_course, clt_course), variant registry, prompt-major graph scheduling, output paths |
| `prompts.py` | 281 | Prompt generators: two-hop facts, addition, multilingual antonyms (en/fr/zh); extras: single-hop, IOI, acronyms |
| `quant.py` | 318 | RTN, NF4, sequential GPTQ (own implementation), matched-norm Gaussian and shuffled-error controls |
| `modeling.py` | 244 | Loads the ReplacementModel, snapshots BF16 weights, switches variants in place, caches GPTQ weights, checks dtype |
| `graphs.py` | 218 | Runs attribution with the BF16 top-1 as fixed target; stores keyed node/edge summaries over the pruning grid |
| `metrics.py` | 159 | Edge/node/weighted/top-K/supernode Jaccard, error mass, replacement score, ambiguity, multiplicity |
| `interventions.py` | 107 | Top-k ablation and steering, random and consensus/fragile baselines, cross-precision transfer |
| `fvu.py` | 84 | Per-layer FVU of the frozen transcoders on each variant |
| `adapt.py` | 137 | Fine-tunes transcoders on each model's activations (early stop on held-out FVU); measures feature drift |
| `kernel_check.py` | 88 | Real bitsandbytes NF4 kernels vs simulated NF4 |
| `stats.py` | 202 | Bootstrap, sign-flip permutation, Holm, Kendall trend test, Spearman, mixed models (raw and adjusted), grouped-CV AUROC, power |
| `worker.py` | 354 | One process per GPU; runs the stage jobs it is given; computes behavior covariates (KL, margins) |
| `run.py` | 281 | Orchestrator: assigns jobs to GPUs, streams logs, enforces deadlines, resumes, launches analysis |
| `analysis.py` | 1,075 | All tables, figures F0–F11, hypothesis verdicts, `report.md` and `summary.json` |
| `tests/test_units.py` | 163 | 10 unit tests: layouts, RTN/NF4 grids, GPTQ beats RTN, keys, metrics, stats, scheduling, trend/adjusted regression |
| `kaggle/cell_template.py` | 218 | Cell driver: settings, install, smoke run, dtype print, auto-scale tiers, main run, zip |
| `build_kaggle_cell.py` | 44 | Embeds the package into `rashomon_circuits/kaggle_cell.py` (4,286 lines) |

## Implementation

Six resumable stages run with one worker process per GPU. Every unit of work (one graph, one intervention set) is its own file, so a stopped run loses nothing that finished.

Pipeline: 1 Behavior → 2 Select → 3 Graphs → 4 Interventions → 5 Controls → 6 Analysis. Stages 1, 3, 4 and 5 run in parallel worker processes, one per GPU; Select and Analysis run once on the CPU over the saved files.

### Variants (course preset)

| Group | Variants | Role |
| --- | --- | --- |
| Reference | BF16 | Every comparison is made against it |
| Quantized | INT8-RTN, INT4-RTN g128, NF4, GPTQ-4 g128 | Main deployment variants |
| Fragile | INT3-RTN, GPTQ-3 | Analysed only where they still agree |
| N2 floor | FP32 compute on BF16 weights | Sanity floor |
| N3 floor | Gaussian s0–s2, shuffled INT4 error | Primary floor |
| Ablation | INT4 attention-only, INT4 MLP-only | Which component drives divergence |
| Adapted | BF16, INT4-RTN, GPTQ-4 with re-fitted transcoders | Model-vs-lens split |

Quantization is simulated in the HF `[out, in]` layout and written back in BF16; embeddings, unembedding, norms and biases stay BF16. GPTQ uses the same symmetric grid as RTN, so the two differ only in GPTQ's error-compensating update.

### Scheduling, budget and robustness

- **Prompt-major rounds.** Graphs are traced in 3 rounds over the prompts, with FP32 first in each round, so a deadline cut leaves every variant with graphs for the same prompts.
- **Deadlines.** A graph deadline leaves 2 h for interventions, controls and analysis; workers stop cleanly when time runs out.
- **OOM retry.** An out-of-memory graph is retried with half the batch and CPU offload.
- **Resume.** Rerunning the same command skips finished files; on Kaggle, `RESUME_FROM` continues a previous session.

| Smoke-run time per graph (projected) | What the main run keeps |
| --- | --- |
| < 40 s | Everything |
| 40–90 s | Drops 3-bit variants and H4 flips |
| > 90 s | Also: adaptation for INT4-RTN only, H3 on INT4-RTN and GPTQ-4 only, 2048 feature nodes |
| Still over budget | Prompts to 12/task, then nodes to 1024, then prompts to 6 |

### Validity checks built in

- **dtype:** every load records the weight and transcoder dtypes and native-BF16 status, and fails if the weights are not the requested dtype.
- **Behavior beyond top-1:** KL(BF16‖q), total variation and logit margins for every prompt and variant.
- **Graph size:** edge and feature counts, weighted distance and replacement score shown next to every d_E.
- **Low-margin prompts:** H1 is also reported by BF16-margin tercile.
- **INT3 rule:** if 3-bit variants would shrink the H2 common set by more than 30%, they are reported separately.
- **Feature identity:** adapted transcoders start from BF16 weights; the share of decoder directions keeping cosine > 0.9 is reported, and F11 is flagged below 90%.

## Results so far

Only engineering results exist: every stage works on CPU, and no scientific claim can be made until the Gemma run. The CPU runs use GPT-2 with random transcoders, so their numbers and verdicts are meaningless and only show that the analysis runs and the report renders.

| Run | Date | Outcome |
| --- | --- | --- |
| Fresh CPU smoke, all stages, new code | 2026-11-30 | 0 failed jobs in 0.89 h; all 12 figures (F0–F11) and 27 tables written; all verdict rows produced |
| Mini run, BF16 + FP32 floor + INT4 (behavior) | 2026-11-30 | dtype check passed at load (float32) and after the floor upcast (float64); KL and margins recorded |
| Unit tests | 2026-11-30 | 10 / 10 pass |
| BF16-weights CPU run (earlier version) | Before 2026-11-30 | Behavior, graphs, interventions, FVU, adaptation and analysis all passed |

Checks the CPU run did confirm:

- The INT3 rule fired correctly: 3-bit variants would have cut the common set from 9 to 6 prompts, so they were reported separately.
- Adaptation early stopping and the feature-identity check ran.
- The model-vs-lens verdict now reads "no change beyond floor" when the frozen distance is already inside δ0, instead of a misleading "lens misfit".

A format sample of `report.md` is in `docs/sample_report_cpu_smoke.md`.

**What the Gemma run will add here:** the noise floors (δ0 for N1/N2/N3), the H1–H4 and model-vs-lens verdicts, the seconds per graph and the chosen tier, and figures F0 (same answer, different graph), F1 (distance vs floors) and F11 (model vs lens).

## Changelog

Newest first.

| Date | Change | Why |
| --- | --- | --- |
| 2026-12-02 | Code and this doc pushed to GitHub: github.com/Vivvek09/rashomon_circuits (doc exported to docs/project_doc.md) | Version control and sharing |
| 2026-11-30 | Fixed model-vs-lens verdict wording; Unicode-safe report printing | Misleading label when frozen d_E was inside δ0; Windows console crash |
| 2026-11-30 | Time-based tiers in the Kaggle cell (< 40 s, 40–90 s, > 90 s per graph); `intervention_variants` setting | Decide what to drop from the smoke timing, using rules fixed in advance |
| 2026-11-30 | dtype check on every model load; printed after the smoke step | Confirm the BF16 reference is really BF16 on a T4 (no native BF16) |
| 2026-11-30 | H1 by BF16-margin tercile; graph sizes next to every distance; INT3 30% rule; adaptation early stop + feature-identity check | Second review: low-margin instability, size effects on Jaccard, shrinking common set, feature drift |
| 2026-11-30 | README rewritten: question as a hypothesis, glossary, fixed pass/fail thresholds, sample report | Graders could not tell what counts as success |
| 2026-11-30 | Positive control (cross-prompt BF16 distance) | Gives d_E a scale |
| 2026-11-30 | Adaptation now for INT4-RTN and GPTQ-4, 12 prompts/task, model-vs-lens split (F11); layer bands moved to `full` | Separate model change from transcoder misfit |
| 2026-11-30 | KL, TV and margins recorded; H3 adjusted for KL, ΔFVU, Δε; H4 output-only baselines | Top-1 agreement hides distribution shifts |
| 2026-11-30 | Prompt-major graph rounds, FP32 first in each round; kernel check last | A deadline used to drop the FP32 floor first |
| 2026-11-30 | H2 on prompts where every variant agrees, plus Kendall trend test | Survivorship bias: 3-bit variants measured on easier prompts |
| 2026-11-30 | N3 made the primary floor (order N3 > N2 > N1 fixed) | N2 made H1 pass almost by construction |
| Before 2026-11-30 | Full pipeline, single Kaggle cell for 2× T4, CPU smoke and BF16-path tests | Initial build |

## How to run, and next steps

### On Kaggle (one cell, both T4 GPUs)

1. On Hugging Face, accept the google/gemma-2-2b licence and create a read token.
2. New Kaggle notebook: Accelerator = GPU T4 x2, Internet = On.
3. Add-ons → Secrets: add `HF_TOKEN` and attach it to the notebook.
4. Paste the whole of `rashomon_circuits/kaggle_cell.py` into one code cell (edit only its SETTINGS block).
5. Save Version → Save & Run All (Commit); the run continues in the background for up to 12 h.
6. Download `rashomon_results.zip` from the version's Output tab.

After the smoke step, read two lines: `dtype check` should show bfloat16 weights (with `native_bf16=False` on a T4), and `benchmark` shows the seconds per graph and the chosen tier. If the session runs out, turn `rc_out` into a Kaggle dataset and set `RESUME_FROM` to continue.

### Locally

```bash
pip install circuit-tracer==0.5.5 bitsandbytes statsmodels datasets pytest
python -m pytest tests -q
python -m rashomon_circuits.run --preset cpu_smoke --out runs/cpu_smoke --gpus 0 --workers 2
python -m rashomon_circuits.run --preset course --out runs/course
python -m rashomon_circuits.analysis --out runs/course
```

After editing any source file, run `python build_kaggle_cell.py` to regenerate the Kaggle cell.

### Next steps

- [ ] Run the Kaggle cell; record the dtype line, seconds per graph and tier here
- [ ] Fill "Results so far" with the floors, H1–H4 and model-vs-lens verdicts and key figures
- [ ] Decide the write-up framing from the model-vs-lens split (mechanism vs lens misfit)
