# Rashomon Circuits

**Research question.** When a weight-quantized LLM gives the *same* top-1 answer as its BF16 original, is the
*mechanism* behind that answer the same? If the attribution graph changes, how much of the change comes from
the model itself, and how much from the interpretability tool (transcoders trained on BF16) fitting the
quantized model worse?

This is a hypothesis to test. The project makes no claim of a finding before it runs. All quantization here
is **simulated**: each weight matrix is quantized and then dequantized back into the BF16 model (see
"Design decisions"). The model is Gemma-2-2B. The variants are INT8/INT4/INT3 round-to-nearest (RTN), NF4,
and GPTQ-4/3.

## Key terms

| Term | Meaning |
|---|---|
| Transcoder (PLT) | A sparse dictionary that replaces one MLP layer with interpretable *features*. We use the public Gemma Scope per-layer transcoders, trained on BF16 Gemma-2-2B. |
| Attribution graph | Produced by [circuit-tracer](https://github.com/safety-research/circuit-tracer) for one prompt. Nodes are input tokens, active transcoder features at (layer, position), *error nodes* (whatever the transcoders fail to reconstruct) and the output logit. Edges are direct linear effects. The graph is pruned to the nodes and edges that carry most of the influence on the answer. |
| Frozen basis | Every variant is read through the **same** BF16 transcoders, so a feature ID means the same thing in every graph. Two graphs can therefore be compared node by node, with nodes keyed by (layer, position, feature id). It also confounds model change with transcoder misfit, which the adaptation control separates. |
| d_E, d_V | 1 − Jaccard overlap of the edge sets (d_E) or feature-node sets (d_V) of two graphs. 0 = identical, 1 = disjoint. Weighted, fixed-budget (top-K edges) and supernode versions are reported too. |
| ε, Δε | Error-node mass: the fraction of influence that flows through error nodes. Δε is its change from BF16 to the variant. |
| τ_n, τ_e | Node and edge pruning thresholds (cumulative-influence fractions). Default (0.8, 0.98). Results are given over the grid {0.7, 0.8, 0.9} × {0.95, 0.98}. |
| Noise floor, δ0 | How much graphs differ for reasons that are *not* quantization. δ0 is the 95th percentile of d_E under a floor. |
| N1 | Re-pruning floor: the BF16 graph compared with itself at other thresholds (CIRCUS-style). |
| N2 | Compute floor: the same BF16 weights run with an FP32 forward pass. This is a sanity check: almost any weight change beats it. |
| **N3 (primary)** | Matched-norm floor: perturbations with exactly the Frobenius norm of the real INT4 error, matrix by matrix. There are 3 Gaussian draws, plus the real INT4 error shuffled to random positions (the design of Kaya et al.). It asks whether the *structure* of quantization error matters beyond its *size*. |
| Rashomon set | All variants whose validation loss is within ε of BF16 (Breiman/Rudin's "many equally good models"). Ambiguity α(δ) is the share of prompts where at least one variant's graph is more than δ away. Explanation multiplicity M is the analogous measure over all pairs. |
| FVU | Fraction of variance unexplained by a transcoder, per layer and variant. It measures how badly the frozen transcoders fit each model. |
| Transfer ratio T | Δ_q / Δ_BF16: the effect of an intervention (feature ablation or steering) chosen on the BF16 graph, measured on the variant, relative to its effect on BF16. |

## Hypotheses and pass/fail criteria (fixed before the main run)

The thresholds below are hard-coded in `analysis.py`, and the verdict column of `report.md` applies them
mechanically.

| | Hypothesis | Test | SUPPORTED if | Output |
|---|---|---|---|---|
| **H1** | Agreeing INT4/NF4 graphs differ beyond the matched-norm floor | Fraction of agreeing prompts with d_E > δ0(**N3**); paired sign-flip permutation test against the N3 controls, Holm-corrected over variants × tasks. N1 and N2 are reported as sanity floors. | ≥ 30% of prompts exceed δ0(N3) | `rq1_distance_vs_floors`, `rq1_by_bf16_margin_tercile`, F1 |
| **H1 control** | INT8 stays inside the floor | Same as H1 | < 30% exceed δ0 | same |
| **H2** | Divergence grows as bits shrink, and GPTQ < RTN | On the *common-agreement* prompts: per-prompt Kendall-τ trend test (bits descending); paired GPTQ-vs-RTN permutation test | trend p < 0.05 with τ > 0; GPTQ median ≤ RTN with p < 0.05 | `rq2_*`, F2 |
| **H3** | BF16-chosen interventions transfer worse where the graph changed | Spearman ρ(T, d_E) with bootstrap CI; mixed model with a random effect per prompt; the same slope **adjusted for KL(BF16‖q), ΔFVU, Δε** | ρ < −0.3 and CI upper bound < 0 | `rq3_*`, F3, F8 |
| **H4** | Δε predicts answer flips | Grouped-CV logistic AUROC; compared with output-only baselines [KL, BF16 margin] and baseline + Δε | AUROC > 0.65 (REFUTED if ≤ 0.55); "adds signal" if + Δε beats the baseline by > 0.02 | `rq4_*`, F5 |
| **Model vs lens** | Part of the graph change survives transcoders re-fitted to each model | 2x2 design per adapted variant: total d_E (frozen) = model part (BF16+adapt vs q+adapt) + lens part | adapted median d_E > δ0 → "change persists" | `adapt_decomposition_model_vs_lens`, F11 |

Validity checks reported next to the verdicts:
- **Positive control.** d_E between BF16 graphs of two different prompts of the same task; this gives the
  scale of a genuinely different circuit. Every variant's d_E is also reported as a fraction of it.
- **Behaviour beyond top-1.** KL(BF16‖q), total variation and logit margins for every prompt and variant.
- **Low-confidence prompts.** H1 is also reported by BF16-margin tercile, because low-margin prompts can
  have unstable graphs even without quantization.
- **Graph size.** Jaccard moves with graph size alone, so edge and feature counts (ratio q/BF16), the
  weighted distance d_w and the replacement score sit next to every d_E.
- **INT3 and the common set.** If the 3-bit variants would shrink the H2 common-agreement set by more than
  30%, they are left out of it and reported separately (`rq2_fragile_separate`).
- **Feature identity under adaptation.** Adapted transcoders start from the BF16 weights and stop when
  held-out FVU stops improving. The share of features whose decoder direction keeps cosine > 0.9 is
  reported. Below 90%, F11 is flagged.
- **dtype.** Every model load records the dtype of the weights and transcoders, the GPU's compute
  capability and whether it has native BF16 (`logs/dtype_check_*.json`). The load fails if the weights
  are not in the requested dtype. On a T4, BF16 is emulated: the rounding is still BF16, but it is slower.
- **Sample sizes.** `report.md` prints the sample sizes actually traced (per task) and which floor was
  primary.

## Layout

```
rashomon_circuits/
  config.py         presets (cpu_smoke, kaggle_smoke, course, full, llama_course, qwen3_course, clt_course),
                    variant registry, prompt-major graph scheduling
  prompts.py        two-hop, addition, multilingual antonyms (+ single-hop, IOI, acronyms)
  quant.py          RTN / NF4 / sequential GPTQ / matched-norm Gaussian + shuffled-error controls
  modeling.py       ReplacementModel loading, BF16 weight snapshot, variant switching, GPTQ cache
  graphs.py         attribution (fixed target = BF16 top-1) -> keyed summaries over the pruning grid
  metrics.py        edge/node/weighted/fixed-budget/supernode Jaccard, ambiguity, discrepancy, M_eps,tau
  interventions.py  ablation/steering transfer, random + consensus/fragile baselines, cross-precision matrix
  fvu.py            frozen-transcoder FVU per layer per variant
  adapt.py          transcoder fine-tuning on each model's activations + feature alignment (2x2 design)
  kernel_check.py   real bitsandbytes NF4 kernels vs simulated NF4
  stats.py          bootstrap, permutation, Holm, trend test, Spearman, (adjusted) mixed effects, grouped-CV AUROC, power
  analysis.py       all tables / figures / report with hypothesis verdicts
  worker.py, run.py one worker per GPU, resumable stages, deadline-aware orchestration
tests/test_units.py     unit tests (GPTQ < RTN output error, NF4 grid, layouts, metrics, stats, scheduling)
build_kaggle_cell.py    embeds the package into rashomon_circuits/kaggle_cell.py
kaggle/cell_template.py the cell's driver code (settings, install, smoke, auto-scale, main run, zip)
rashomon_circuits/kaggle_cell.py   the whole project as ONE Kaggle cell (generated; do not edit by hand)
docs/project_doc.md              codebase, implementation, results and changelog (export of the living doc)
docs/sample_report_cpu_smoke.md  what report.md looks like (CPU smoke run: GPT-2 + RANDOM transcoders,
                                 so the numbers mean nothing; it only shows the format)
```

## Stages

| Stage | What it does | Output |
|---|---|---|
| behavior | For every prompt and variant: top-1/top-20, answer log-prob, KL(BF16‖q), TV, logit margins; also validation loss | `behavior/<variant>.json` |
| select | Agreement rates; drops variants below `min_agree_rate`; picks the agreeing, flip, ablation and adaptation prompts | `selection.json` |
| graphs | One attribution graph per (variant, prompt), target = BF16 top-1, summarized over the pruning grid. Scheduled **prompt-major** in `graph_rounds` rounds, with FP32 first in each round. If time runs out, every variant has graphs for the same prompts. | `graphs/<variant>/<prompt>.npz`, `graph_json/` |
| interventions | Top-k ablation (k = 1, 3, 10), steering (s = −2, −1, 0.5, 2), random-matched, consensus/fragile, cross-precision | `interventions/<variant>/<prompt>.json` |
| controls | FVU per layer; transcoder adaptation and adapted graphs; real-kernel NF4 check last | `fvu/`, `adapt/`, `graphs/*+adapt/`, `kernel_check/` |
| analysis | H1–H4, model-vs-lens split, Rashomon-set metrics, tables T1/T2, figures F0–F11 | `results/` |

## How to run on Kaggle (one cell, both T4 GPUs)

1. On Hugging Face, open <https://huggingface.co/google/gemma-2-2b> and accept the licence. Then create a
   *read* token under Settings → Access Tokens.
2. On Kaggle, create a new notebook. In the right panel set **Accelerator = GPU T4 x2** and
   **Internet = On**.
3. In the notebook, open **Add-ons → Secrets** and add a secret named `HF_TOKEN` that holds your token.
   Switch on "attach to notebook".
4. Open `rashomon_circuits/kaggle_cell.py`. Copy its whole content into one code cell.
5. Optional: edit the SETTINGS block at the top of the cell. `PRESET = "course"` is the default and is
   sized for one session.
6. Click **Save Version → Save & Run All (Commit)**. A commit run continues in the background for up to
   12 h, and its `/kaggle/working` output is kept. (Interactive "Run" also works, but the session stops
   when the browser is idle.)
7. When the run is done, open the version's **Output** tab and download `rashomon_results.zip`. It
   contains `results/report.md`, `results/tables/*.csv|.tex`, `results/figs/*.png|.pdf` and the logs.

The cell does these steps in order:
1. Installs `circuit-tracer==0.5.5`, `bitsandbytes` and `statsmodels`.
2. Writes the package to `/kaggle/working/rashomon-circuits`.
3. Runs the unit tests.
4. Runs a real-Gemma smoke pass of every stage (`kaggle_smoke`, about 30 min), which also measures the
   seconds per graph.
5. Auto-scales the course run from that measurement, projected to the main node budget. The rules are
   fixed in advance; the decision is printed and saved to `autoscale_decision.json`.
   - **< 40 s per graph:** run everything.
   - **40–90 s:** drop the 3-bit variants and the flip set (H4).
   - **> 90 s:** also adapt only INT4-RTN, run interventions (H3) on INT4-RTN and GPTQ-4 only, and use
     2048 feature nodes.
   - **If it still does not fit:** cut prompts per task to 12, then `max_feature_nodes` down to 1024, then
     prompts down to 6.
6. Runs the main pipeline with one worker per GPU.
7. Shows the report and figures.
8. Zips the results.

**Check two lines after the smoke step.**
- The `dtype check` line should report bfloat16 weights, with `native_bf16=False` on a T4. False is
  expected there: BF16 is emulated, which is slower but still BF16.
- The `benchmark` line shows the seconds per graph and the chosen tier.

### If the session runs out of time

Every unit of work is a separate file, so a stopped run loses nothing that finished. To continue:

1. From the finished version's Output tab, choose **New Dataset** to turn `rc_out` into a Kaggle dataset.
2. Add that dataset to a new notebook version.
3. Set `RESUME_FROM = "/kaggle/input/<dataset-name>/rc_out"` and run the cell again. Finished work is
   skipped.

## How to run locally / on a bigger GPU

```bash
pip install circuit-tracer==0.5.5 bitsandbytes statsmodels datasets pytest
export HF_TOKEN=hf_...                       # account that accepted the Gemma licence
python -m pytest tests -q                     # unit tests (CPU)
python -m rashomon_circuits.run --preset cpu_smoke --out runs/cpu_smoke --gpus 0 --workers 2   # CPU, GPT-2 + random transcoders
python -m rashomon_circuits.run --preset course --out runs/course       # uses all visible GPUs
python -m rashomon_circuits.run --preset full   --out runs/full         # proposal scale (A100/H100, resumable)
python -m rashomon_circuits.analysis --out runs/course                  # re-run only the analysis
python -m rashomon_circuits.run --out runs/course --stages graphs,analysis  # run selected stages
python -m rashomon_circuits.run --preset course --out runs/x --overrides '{"n_agree_per_task": 40}'
```

Extensions:
- `--preset llama_course`: Llama-3.2-1B with ReLU transcoders.
- `--preset clt_course`: the 426K cross-layer transcoder. Needs a GPU with 40 GB or more. FVU and
  adaptation are skipped for CLTs.
- `--preset qwen3_course`: Qwen3-1.7B. **Untested**; needs a TransformerLens build that supports Qwen3.
- `full` adds the four INT4 layer-band ablations, which the course preset drops to make room for the
  adaptation control.
- Gemma-3 is not supported: its transcoders need circuit-tracer's nnsight backend, and the quantizer
  here addresses TransformerLens parameter names.

After you edit any source file, run `python build_kaggle_cell.py` to regenerate the Kaggle cell.

## Design decisions to know

* **Simulated weight-only quantization.**
  - Each matrix is quantized and then dequantized in the HF `[out, in]` layout, and the result is written
    back into the BF16 ReplacementModel. This keeps every circuit-tracer hook working and separates weight
    rounding from kernel numerics.
  - Dequantized values are stored in BF16, as real bitsandbytes and GPTQ kernels also compute in BF16. The
    weight error is reported *after* that cast.
  - `kernel_check` compares the simulation with real bitsandbytes NF4 kernels (weights matrix by matrix,
    plus logits).
  - Embeddings, unembedding, norms and biases stay in BF16.
* **GPTQ** is implemented here (sequential, layer by layer, calibrated on wikitext-2). It uses the same
  symmetric grid as RTN, so GPTQ and RTN differ only in the error-compensating update. The unit tests
  check that it beats RTN on output error.
* **Fixed target.** Every graph for a prompt attributes the BF16 top-1 token, so the logit nodes are
  identical across variants.
* **N3 is the primary floor.** It is the only floor that separates the structure of quantization error from
  its size. The floor order (N3 > N2 > N1) is fixed in the code, not chosen after seeing results.
* **N2 on a T4.** FP32 weights plus encoders do not fit in 16 GB. So N2 up-casts the *same BF16 weights* to
  FP32 on the GPU, with lazily loaded encoders. N2 is therefore a pure compute-precision floor.
* **Transfer ratio.** T is computed only where |Δ_BF16| > 0.1 and is clipped to ±3 for regression. Sign
  agreement and |Δ_q − Δ_BF16| are reported as well, because ratios are unstable near zero.
* **What the results can and cannot say.** With about 20 prompts per task, results are per-prompt paired
  comparisons with bootstrap confidence intervals and Holm correction. The power analysis in `report.md`
  states what effect sizes this n can detect. A positive H1 together with a large "lens" share in F11 means
  "the transcoders stop fitting", not "the mechanism changed". Report it that way.
