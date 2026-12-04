# Evidence entered the shortlist less often in both HotpotQA trajectories

From updates 64 to 256, annotated evidence appeared in the top four of **13.77% → 10.49%** of measured head views for linear and **13.95% → 10.63%** for SiLU. The difference in these changes is **−0.03 percentage points [−0.27, +0.19]**. Relative ranking of the two compared spans stayed near 49.2% for both variants. These measurements use the same **188 archived development questions** with exact evidence and foil spans in both answer orders. [Frozen replay](DEVELOPMENT_PROTOCOL.md) · [Exact score-observer check](NATIVE_PARITY.md)

![Linked and unlinked HotpotQA trajectories through four updates, showing gold–foil rank, top-four evidence hits, and strict both-order retrieval](../../../docs/demo/media/hotpot-forward-development.png)

| Update | Gold beats foil, linear / SiLU | Evidence in top four, linear / SiLU | Strict both orders, linear / SiLU |
| ---: | ---: | ---: | ---: |
| 64 | 49.18% / 49.19% | 13.77% / 13.95% | 68.92% / 67.71% |
| 128 | 49.09% / 49.09% | 11.34% / 11.29% | 67.71% / 67.01% |
| 192 | 49.23% / 49.22% | 10.74% / 10.79% | 67.36% / 67.01% |
| 256 | 49.22% / 49.21% | 10.49% / 10.63% | 67.71% / 68.06% |

The first two columns of measurements average the 188 families with exact span masks over both orders, four layers, four heads and three equally weighted fixed fits. The strict outcome requires both answer orders on all 192 families. The figure uses the 188 shared span families for all panels. Two independent source scans identify the same 95 linked and 93 unlinked geometry families. Three selected foil sentences were partially truncated and one gold span had fewer than four tokens after removing answer and title mentions. Every original prompt reproduced exactly. [Span receipt](development-spans.safe.json)

| Paired SiLU-versus-linear comparison | Pooled | Linked | Unlinked |
| --- | ---: | ---: | ---: |
| Change in gold–foil rank over training, pp | −0.03 [−0.06, +0.01] | −0.043 [−0.088, +0.004] | −0.01 [−0.06, +0.04] |
| Change in rank against all other legal keys, pp | −0.12 [−0.14, −0.10] | −0.14 [−0.16, −0.11] | −0.10 [−0.14, −0.06] |
| Change in evidence hits over training, pp | −0.03 [−0.27, +0.19] | +0.04 [−0.31, +0.39] | −0.11 [−0.40, +0.18] |
| Change in strict retrieval over training, pp | +1.56 [+0.17, +2.95] | +1.74 [0.00, +3.82] | +1.39 [−0.35, +3.47] |
| Strict retrieval difference at update 256, pp | +0.35 [−0.52, +1.39] | −0.35 [−1.74, +0.69] | +1.04 [−0.35, +2.78] |

Each paired interval resamples whole families with the three fits fixed and both answer orders kept together. The change comparisons subtract the linear 64-to-256 change from the SiLU change. SiLU starts behind in strict accuracy and recovers to a small final difference on this reused panel. The final-query evidence-hit and rank trajectories supply no corresponding gain. The passive score measure concerns specific annotated spans. Other tokens and earlier computation can contribute to the answer, and this replay leaves independent transfer and causal use of the measured spans open. [Checked relationship between rank and access](RANK_CERTIFICATE.md)

The three replay fits completed on HiPerGator as `54116684`, `54116685` and `54116568`. The independently reproduced CPU spans ran as `54116898` and `54116899`. Owner grade `54120172` checked all archive margins and both span replicas before emitting safe SHA-256 `b3c7729a5f7230a5ca2a198fba7d24db64e849210bfeba98b9a6fc5097701457`. [Pooled receipt](forward-geometry-development.safe.json) · [Vector figure](../../../docs/demo/media/hotpot-forward-development.pdf) · [Reducer](reduce_development_geometry.py)
