"""Rashomon Circuits: quantized LLMs that agree on the answer can disagree on the mechanism.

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
