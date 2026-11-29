# Endpoint supervision reverses with length on held-out 2Wiki

Use a new 128-question 2WikiMultiHopQA panel with 64 linked and 64 unlinked distractors. Exclude the earlier 2Wiki reservations and all HotpotQA evidence-training document identities, normalized titles and body fingerprints, including filler. The frozen questions, earlier text and endpoint options are shared across 4K and 8K. Evaluate the three matched protected-trained checkpoints with protected inference and fixed parameters. [Source controls and matched training](EVIDENCE_LOSS.md)

| Width | Distractors | Control mirrored | Evidence-supervised mirrored | Paired effect, pp [95% CI] |
| --- | --- | ---: | ---: | ---: |
| 4K | All | 52.08% | 63.54% | +11.46 [+1.82, +20.84] |
| 4K | Linked | 36.46% | 60.94% | +24.48 [+10.42, +38.02] |
| 4K | Unlinked | 67.71% | 66.15% | −1.56 [−14.06, +10.94] |
| 8K | All | 61.72% | 52.34% | −9.38 [−17.71, −1.04] |
| 8K | Linked | 58.33% | 49.48% | −8.85 [−20.31, +3.12] |
| 8K | Unlinked | 65.10% | 55.21% | −9.90 [−21.88, +1.56] |

The paired 8K-minus-4K change in the supervision effect is **−20.83 points [−31.25, −10.16]**. Its direction is negative in all three seeds. The linked interaction is −33.33 points [−48.44, −17.71]. The same fixed lexical reference scored 55.47% using the question and endpoints and 85.16% with earlier text on these questions. With earlier text it reached 73.44% on linked cases and 96.88% on unlinked ones. On the second 2Wiki panel frozen for direct-route supervision, the earlier-aware lexical reference scores 87.50% overall, 78.12% linked and 96.88% unlinked. These controls use the supplied earlier passage and no corpus search.

The results narrow the practical claim to endpoint adaptation on specific held-out formats and lengths. The sign reversal makes earlier block-selection interventions and a harder MuSiQue comparison more informative than further HotpotQA-only fitting. The same words remain available to the lexical reference at both lengths, so its accuracy is constant by design.

CPU jobs 53234357 and 53257671 prepared the first panel and ran both lexical audits. GPU jobs 53255695, 53255696 and 53257752 completed the six transfer evaluations. Family-bootstrap intervals condition on the measured seeds.

[Paired transfer and width interaction](../../results/general_benchmarks_evidence_loss/twowiki-transfer-summary.json) · [Raw evaluation receipts](../../results/general_benchmarks_evidence_loss/twowiki-transfer-outcomes.json.gz) · [Held-out manifest](../../results/general_benchmarks_evidence_loss/twowiki-manifest.json) · [2Wiki lexical audits](../../results/general_benchmarks_evidence_loss/endpoint-lexical-twowiki.json)
