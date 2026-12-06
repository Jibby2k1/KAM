# Can prefix geometry choose among compatible memory records?

A successor ranker learned a small signal on previously opened text. Its gain over the original read was positive on cross-fitted OpenStax chapters and on UK meeting minutes. The pooled book interval spanned zero. The ranker missed the threshold for advancing to a fresh held cohort.

## What changes in the model

Imagine that the record list contains “the rate rose” and “the rate fell.” Once the reader has observed “rate,” it keeps both records and predicts the next token using their relative weights. The probe adjusts only those weights. The frozen DistilGPT-2 predictions, original cache gate, candidate list, and first-token scores remain fixed. If all compatible records have the same successor, their relative order has no effect. Lean verifies that result as well as probability normalization and the unchanged probability of a successor absent from the lists. [Formal statements](ConditionalSuccessor.lean) · [Axiom audit](lean-verification.txt)

The seven-feature map uses record age, matched suffix depth, longer exact suffix overlap, prefix token overlap in two windows, and the cosine of mean frozen token embeddings at two scales. A two-feature control uses age and depth alone. Two shams reassign the extra features within a single record list or within an intact document. The fitted map adds a bounded log weight and minimizes absolute next-token NLL. All fitted comparisons use the same optimizer and regularization. No raw model predictions, source text or pretrained weights are included in this release. [Opened analysis protocol](OPENED_PROTOCOL.md)

## Results

All scores use previously opened sources. The OpenStax result leaves one chapter out per fit. The scorer fitted on all 46 chapters is then applied unchanged to eight 2025 Bank of England meetings and intact blocks from Van Loon and Washington. The bootstrap uses chapters, meetings or book blocks, with the book draws stratified by title. [Source manifests](../common_pretrained_identity/held-source.json) · [Paired output](opened-results.json)

| Opened cohort | Subwords | Ambiguous / correct successor available | Original → geometry PPL | Geometry gain over original, nats/subword |
| --- | ---: | ---: | ---: | ---: |
| OpenStax Economics and Philosophy | 29,440 | 3,034 / 1,044 | 24.18015 → 24.17516 | +0.000206 [+0.000081, +0.000355] |
| UK minutes | 12,288 | 1,345 / 426 | 37.53278 → 37.52321 | +0.000255 [+0.000086, +0.000446] |
| Van Loon | 20,992 | 1,265 / 234 | 44.13486 → 44.13336 | +0.000034 |
| Washington | 12,096 | 923 / 188 | 35.06358 → 35.06296 | +0.000018 |
| Pooled books | 33,088 | 2,188 / 422 | — | +0.000028 [−0.000018, +0.000082] |

On development the gain over age and depth was **0.000170 [0.000071, 0.000284]**, below the **0.000250** threshold. With both shams, development gains were below **0.000073**. Shuffled features still captured roughly half the observed minutes gain. Available-answer accuracy moved from **60.92% to 61.88%** on the chapters and **59.15% to 60.09%** on the minutes. On Washington it fell from **58.51% to 54.79%** while likelihood barely improved. This difference between accuracy and likelihood is informative because changing probability on a correct successor does not always change which successor ranks first. [Calibration and grouped intervals](opened-results.json)

## How much does the score cap constrain the result?

Suppose the original read gives combined mass $q$ to all records with the correct successor. If every log weight can move by up to $c$, the most favorable change multiplies the matching weights by $e^c$ and the other weights by $e^{-c}$. The maximum correct-successor mass is therefore

$$q_{\max} = \frac{q e^{2c}}{1-q+q e^{2c}}.$$

The finite group-mass inequality is checked in Lean. The formula also matches brute enumeration of 252 small cases. With $c=2$, the hindsight oracle retains **94–95%** of the unrestricted ceiling on each source. The learned ranker recovers about **4%** of the bounded oracle gain on development and UK minutes and about **1%** on the pooled books. The oracle uses the answer when choosing weights, so this comparison measures the potential of the available records and residual range. It does not imply that the query features contain that information. [Oracle accounting](cap-audit.json) · [Three-panel figure](https://www.raulv.dev/KAM/research-archive.html#conditional-successor)

## Replay

The probe reuses the fit tapes of the [joint model](../retained_joint/RESULT.md), the [frozen development predictions](../gate_factorial/RESULT.md), and the earlier [pretrained matched-adapter sources and frozen captures](../common_pretrained_identity/RESULT.md). Materialize those prior runs from their receipts. Use a common parent containing the original run directory names `retained-joint`, `gate-factorial`, and `common-pretrained-identity`, the earlier `openstax-switch/documents.json`, and the pinned model under `subword-occurrence-write/model`. The script checks raw source, candidate tape, model and probability hashes before analysis. From this script directory:

```bash
export PYTHONPATH=../gate_factorial:../common_pretrained_identity:../retained_joint:../retained_cross:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python probe.py "$prior_root" opened-results.json
python cap_audit.py "$prior_root" cap-audit.json
python plot_opened.py opened-results.json cap-audit.json conditional-successor.png
```

The opened scorecard replays byte for byte on CPU. The probe trains a small score map, so it required no GPU allocation. [Replay receipt](replay.txt)
