> **Format sample only.** Produced by the `cpu_smoke` preset: GPT-2 with RANDOM transcoders on CPU, 2-3 prompts per task. The numbers and verdicts are meaningless; this file only shows what `results/report.md` looks like after a real run.

# Rashomon Circuits — results (cpu_smoke)

Model `gpt2` + frozen transcoders `random:512`, dtype float32. Quantization is **simulated** (weights quantized, then dequantized back into the BF16 model).

**Question.** When a quantized model gives the same top-1 answer as BF16, does its attribution graph (the features and edges that produce the answer) change by more than calibrated noise, and how much of that change is the model itself versus the BF16-trained transcoders fitting it worse?

- **H1** graphs of agreeing INT4/NF4 variants differ beyond the primary noise floor (N3, matched-norm perturbations) on at least 30% of prompts.
- **H2** divergence grows as bits shrink, and GPTQ < RTN at equal bits (common-agreement prompts).
- **H3** interventions chosen on the BF16 graph transfer worse where the graph changed more (also after controlling for KL, ΔFVU and Δε).
- **H4** the error-node mass change Δε predicts answer flips, beyond output-only baselines (KL, BF16 margin).
- **Model vs lens**: transcoders re-fitted to each model split the graph change into a model part and a transcoder-misfit part.

Sample sizes actually traced: main 9 agreeing prompts (acronym=1, antonym=2, ioi=2, singlehop=2, twohop=2; requested 2/task), 3 flip prompts, 5 ablation prompts, 5 adaptation prompts. Default pruning (τ_n, τ_e) = (0.8, 0.98). Positive control (BF16 graphs of two different same-task prompts): median d_E = 0.998; this is the scale of a genuinely different circuit.

## Hypothesis verdicts

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1 | INT4-RTN g128: 0% of agreeing prompts exceed δ0(N3)=0.570 (threshold 30%); paired test vs N3 Holm p=1; sanity floors: 0% > δ0(N1)=0.874; 100% > δ0(N2)=0.000; positive-control ceiling d_E=0.998 | **REFUTED** |
| H1 | NF4 (bnb, b64): 0% of agreeing prompts exceed δ0(N3)=0.570 (threshold 30%); paired test vs N3 Holm p=1; sanity floors: 0% > δ0(N1)=0.874; 100% > δ0(N2)=0.000; positive-control ceiling d_E=0.998 | **REFUTED** |
| H1 (control) | INT8-RTN (per-ch) inside floor (expected): yes | **AS EXPECTED** |
| H2 (trend test) | rtn: mean Kendall τ=1.00 (n=9, p=0.0199) | **SUPPORTED** |
| H2 | monotone medians in bits within families (n=9 common prompts): {'rtn': {'order': [(8, 0.1345), (4, 0.4982)], 'monotone': True}, 'gptq': {'order': [(4, 0.4043)], 'monotone': None}} | **SUPPORTED** |
| H2 | GPTQ < RTN at equal bits: 4b 0.404 vs 0.498 (p=0.254) | **WEAK (direction only)** |
| H3 | Spearman rho(T, d_E) = -0.251 [-0.527, 0.144], n=40; mixed-effects slope -0.644 (p=0.462); adjusted for [kl,d_fvu,d_err] slope -2.649 (p=0.0411) | **REFUTED** |
| RQ5 | consensus features transfer better than fragile ones: median |T-1| 0.576 vs 0.392 (p=0.388) | **NOT SUPPORTED** |
| H4 | grouped-CV AUROC(Δε -> flip) = 0.778 [0.573, 0.966] (n=24, flips=9); raw AUROC 0.178; output-only baseline [KL, BF16 margin] 0.763 -> with Δε 0.859 | **SUPPORTED** |
| H4 (beyond output shift) | adding Δε to [KL, BF16 margin] changes AUROC by +0.096 | **ADDS SIGNAL** |
| Adaptation validity | mean fraction of features with decoder self-cosine > 0.9 after adaptation = 100.0%; mean steps used 3 | **FEATURE IDS PRESERVED** |
| Model vs lens (INT4-RTN g128) | median d_E frozen 0.498 -> adapted 0.502; model share 101% [95%, 113%] (n=5, δ0=0.570) | **NO CHANGE BEYOND FLOOR (frozen d_E <= δ0)** |

## Noise floors (95th percentile of d_E)

- N1: δ0 = 0.8744  (n = 45)
- N2: δ0 = 0.0000  (n = 9)
- N3: δ0 = 0.5701  (n = 18)
- primary floor for H1: N3 (fixed order N3 > N2 > N1; a floor is skipped only if it is missing or degenerate with δ0 = 0)

## Agreement and selection

| variant | top-1 agreement with BF16 |
|---|---|
| BF16 | 1.000 |
| FP32 (N2) | 1.000 |
| INT8-RTN (per-ch) | 0.944 |
| INT4 attn-only | 0.889 |
| GPTQ-4bit g128 | 0.833 |
| INT4 layers 0-2 | 0.806 |
| NF4 (bnb, b64) | 0.750 |
| INT4-RTN g128 | 0.667 |
| Shuffled-error s0 | 0.667 |
| Gauss-matched s0 | 0.472 |
| GPTQ-3bit g128 | 0.444 |

## Compute
Mean attribution time per graph: 19.1s -> proposal scale (6,000 graphs) ≈ 32 GPU-hours on this hardware.

Power (McNemar, 10-pt ambiguity difference, 30% discordance): n=200 -> 0.74; this run (n=9) -> 0.08.

## Notes

- H2 uses the common-agreement set: n=9 prompts (main only: 3-bit variants would cut the set from 9 to 6 prompts; reported separately in rq2_fragile_separate).
- Across variants, Spearman(ΔFVU, median d_E) = -0.90 (n=9). Compare quantized variants with the N3 controls at the same perturbation norm: similar ΔFVU but different d_E means the graph change is not just dictionary misfit.

## Files

Tables: `results/tables/` (CSV + LaTeX). Figures: `results/figs/` (PNG + PDF): F0 side-by-side graphs, F1 distance CDF vs floors, F2 ambiguity vs δ, F3 transfer vs distance, F4 per-layer edge survival, F5 ROC error mass, F6 behaviour vs circuit fidelity, F7 multiplicity vs #configs, F8 cross-precision transfer matrix, F9 component/layer ablation, F10 FVU per layer, F11 model-vs-lens decomposition. Raw: `results/distances.csv`, `results/interventions.csv`; circuit-tracer JSON for the example graphs in `graph_json/` (open with `circuit_tracer.frontend.local_server.serve`).