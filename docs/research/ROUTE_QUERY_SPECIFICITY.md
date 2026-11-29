# Does the router follow which genuine bridge the question needs?

The bridge-versus-background crossover established that shortlist membership follows passage content at fixed sites. Those contents also differed in style and evidence cues. Present genuine bridges for two disjoint MuSiQue questions together and ask whether selection follows the requested evidence when both bodies and both positions stay fixed. [Bridge and background crossover](ROUTE_CONTENT_CROSSOVER.md#matched-hpg-results)

Pair the 64 frozen two-hop questions by linkage, without shared question families, supporting or candidate paragraphs, titles, or literal bridge anchors in the other question and its visible candidate or evidence text. Match deterministically, preferring similar annotated bridge lengths. Require at least 24 pairs and at least 12 per linkage condition. Both source passages retain every exact token and the annotated block targets inherited from the original source. Put both bodies in equal-width slots with their original within-block offsets. Assign the two older sites by pair hash, with the first between blocks 26 and 39 and the second between 62 and 75. Choose a frozen PG-19 carrier whose visible text contains neither bridge anchor. Swap the complete slots in the second orientation and verify identical token multisets and identical tokens outside the two slots.

Put the question and candidate pair near the end, after both bridge sites. The same earlier prefix is present under every question, terminal pair and answer order for a given orientation. Cross native question 1 or 2 with terminal pair 1 or 2 while holding that prefix fixed. The second factor tests cues from the terminal candidate text. The two incongruent conditions measure only routing. The two congruent conditions also measure mirrored answer accuracy. The rewritten order and PG-19 filler make this a controlled relevance diagnostic on natural source evidence.

Evaluate the three paired position-varied protected checkpoints per arm, endpoint-only versus endpoint plus all-head routing at weight 0.1. At the final query tile, record the actual fraction selecting each bridge target over both answer orders and query heads at layers 8, 16 and 24. Compare hits for each bridge with both cues aligned to its source question versus aligned to the other, averaging across bodies, sites and layers. Any bridge preference that depends only on body and site cancels. Examine question-only and terminal-only switches with the other factor held fixed and averaged over both levels.

The primary contrast is the supervision effect on congruent-cue route preference. Require at least 10 points, a paired 95% lower bound above zero and positive estimates in all three seeds. Bootstrap connected components of the paired question families, with the original seed pairing. Separately test whether the question-only supervision effect has a lower bound above zero, and report answers, linkage and layer breakdowns. The native questions were used for earlier diagnostics and never for fitting these checkpoints.

## Matched HPG results

CPU job 53288485 certified 32 disjoint-within-pair question pairs, including 16 per linkage condition. There were 22 connected family components. All six RTX PRO 6000 evaluations completed.

| Cue changed | Endpoint-only hit contrast | Route-supervised hit contrast | Matched increase |
| --- | ---: | ---: | ---: |
| Congruent question and terminal pair | +2.99 points | +4.16 points | +1.17 points [0.20, 2.07] |
| Question only | −0.12 | −0.21 | −0.09 [−0.40, +0.12] |
| Terminal pair only | +3.12 | +4.37 | +1.25 [0.32, 2.26] |

The congruent-cue estimate was positive in all three seeds and missed the 10-point target. The separate question-only gate also failed. The increased route preference is accounted for by the terminal-candidate marginal effect in this balanced factorial. Lean verifies the exact algebra that adds the two marginal effects to obtain the congruent-cue contrast. [Factorial identity](PositionCoverage.lean)

The congruent-cue supervision effect was +1.21 points [−0.69, +2.77] on linked questions and +1.12 [+0.61, +2.05] on unlinked questions. Per-layer route-supervised hit contrasts at layers 8, 16 and 24 were +3.95, +5.02 and +3.51 points. Congruent mirrored endpoint accuracy declined from 63.28% to 51.04% with routing supervision, a change of −12.24 points [−19.32, −4.56]. The question is late in the prompt and both genuine passages precede it. The effect concerns this controlled rendering and these fitted checkpoints. [Frozen input certificate](../../results/general_benchmarks_evidence_loss/route-query-manifest.json) · [Paired summary](../../results/general_benchmarks_evidence_loss/route-query-summary.json) · [Hashed outcomes](../../results/general_benchmarks_evidence_loss/route-query-outcomes.json.gz)

![Matched long-context results showing bridge-block hits by displacement, route preference under separate content and question changes, and answerability accuracy with strict and half-credit tie scoring](../../results/general_benchmarks_evidence_loss/routing-diagnostics.png)
