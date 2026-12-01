# Retained expert values and learned routes after a task switch

This generated diagnostic continues the sequential-interference question with a different task family. The query names one of four topics, carries a visible regime scalar, and contains seven nuisance features. Each topic changes its class at the switch. The model stores 512 learned scalar parameters in the dot router and vector bank. Six paired seeds use the same generated old and new exposure for top-four and full-read arms. Their old fit boundaries and held-out new scores determine whether both tasks were actually acquired. [Frozen protocol](protocol.json)

The fixed-support assay duplicates the trained old-facing value rows into reserved rows at the switch and uses identical fresh optimizer settings in both continuations. All 576 supervised updates matched exactly on new logits, selected gradients, trained value rows and their AdamW moments under the support renaming. The disjoint branch preserved old logits bitwise at every tested age. Sharing the old-facing rows instead raised old loss **1.98835 nats** relative to disjoint writes, with a paired interval **[1.98698, 1.99002]**. The matched new trajectory isolates actual support reuse as the cause in this control.

| Measurement | Native top four | Full read |
| --- | ---: | ---: |
| Old NLL rise from own boundary | +7.23718 | +5.59675 |
| Equal-path value contribution | +3.60969 | +2.94851 |
| Equal-path router contribution | +3.62750 | +2.64824 |
| Value–router interaction | +6.17957 | +5.10432 |
| Weighting change on fixed old IDs, final values | +1.04344 | +5.20040 |
| Membership change after fixed-ID reweighting, final values | +5.67383 | 0.00000 |

All acquisition checks passed. The native value-minus-route difference was **−0.01781 nats [−0.07775, +0.04521]**, which missed the registered dominance rule. The top-four membership changed on **99.967%** of old probes. The interaction is large relative to either single-module change at the old counterpart state. The equal-path convention assigns half the interaction to each component. The fixed-ID path evaluates a conditional restoration at final values. Full read uses all 32 candidates and the same batch exposure. Its paired old-loss rise was **1.64043 nats lower [1.40511, 1.89049]** on this generated switch. It used a different read operator and learned an independent trajectory. [Numeric receipt](../../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-summary.json.gz)

In independent continuing fits from the native old state, values-only training caused **+3.63419 nats** of forgetting and routes-only training caused **+1.11656**. These are trajectory interventions. The final joint model's parameters can develop interdependence absent from a frozen-module fit. The zero-current-gradient continuation changed old NLL by **−0.000386 nats**. Even rows never selected in new native training moved by up to **0.00257** in value-vector Euclidean norm while inherited moments decayed. Actual writes, rather than the set visited by the current gradient, determine whether a fixed read is preserved.

Five Lean theorems verify conditional preservation under disjoint realized writes and the scalar endpoint decomposition. They establish that equal-path dominance reduces algebraically to the difference between the two hybrid losses, and that allocating the interaction in another fraction leaves the total unchanged. The assumptions fix read membership and coefficients for the locality theorem. Lean 4.23.0 and Mathlib compiled the source with warnings as errors. [Proof](ExpertReadLocality.lean), [axiom audit](../../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-lean-audit.txt)

The observed effect sizes concern this two-regime generated standalone bank with conflicting class assignments. Transformer retention, natural-text transfer and matched-compute comparisons require separate experiments.

## Replay

Verify the archived receipts with `python3.11 -B scripts/replay_inputs/generated_expert_retention/archive.py` from the KAM root. The verifier requires NumPy. `--prepare` restores the two exact archived output directories and verifies their paired results.

Use Python 3.11, NumPy 2.4.6 and PyTorch 2.10.0 to generate new receipts with the pinned KAM expert and router files. Run from this experiment directory with `repo` pointing to the KAM checkout and `work` and `replay` to fresh paths. The independent run reproduced all panel hashes and numerical outcome fields. [Verification](../../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-replay-verification.json)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B run.py freeze --repo "$repo" --work "$work"
python3.11 -B run.py run --repo "$repo" --work "$work"
PYTHONHASHSEED=15 python3.11 -B run.py freeze --repo "$repo" --work "$replay"
PYTHONHASHSEED=15 python3.11 -B run.py run --repo "$repo" --work "$replay"
python3.11 -B verify.py --original "$work" --replay "$replay"
```
