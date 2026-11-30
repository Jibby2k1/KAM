# When can a reader safely commit to one retrieval path?

Two-step retrieval usually chooses an earlier passage and only then scores an endpoint. Keeping both path scores can recover answers when the first choice is uncertain. It also costs a second conditional read. Let $p$ be the model score assigned to the selected earlier passage, $r$ the conditional probability it assigns to endpoint B, and $u$ the uncomputed probability on the other path. The marginalized endpoint score is $pr+(1-p)u$. For every $u$ between zero and one, the score lies in $[pr,pr+1-p]$.

If the interval lies wholly above or wholly below one half, the endpoint choice is already determined. Lean proves this condition is exact for strict decisions over arbitrary unseen conditional scores, since the endpoints correspond to $u=0$ and $u=1$. Replay uses exact rational arithmetic on the binary64 scores actually emitted by the model. The scores are comparative readout weights. The certificate preserves the same scored mixture and imposes no calibration assumption about real-world probabilities. It certifies the final endpoint choice, while the selected support path can still change. [Lean interval and exact stopping conditions](EvidenceComposition.lean)

## Matched natural evidence

Use original publisher questions and two candidate earlier passages and endpoints. In HotpotQA, one path is the annotated hard bridge and the other comes from two native distractors in the same release context, with an explicit link from the distractor earlier passage to its endpoint. Keep candidates from all known prior question IDs and source title groups outside the new panel. Record whether the gold earlier passage also mentions the foil endpoint. In 2Wiki, cross two original natural evidence chains that share the final relation and verify that their annotated endpoints and answers remain visible. The number of relation families in 2Wiki may limit transfer evidence. Keep each manuscript question and answer untouched. This is fixed-pool routing with supplied context and native distractors. An initial capacity scan yielded only five eligible matched MuSiQue pairs after reservations. The earliest HotpotQA screen capped all four passages at 256 E5 tokens and found 92 independent chains. Before model scoring, extend the natural passage cap to 384 to fit the Llama reader and include untouched published development records under the same reserves.

Use one frozen Llama 3 8B Instruct checkpoint. Measure:

- Direct endpoint selection with both earlier candidates.
- Hard routing, which scores the two earlier candidates and uses the conditional endpoint choice from only the preferred one.
- Full probability mixture of both conditional scores.
- The certified selective mixture, which needs the second conditional only when it can still change the endpoint. Evaluate both conditionals for verification and replay the reduced work from separate measured calls.

Every decision uses both A/B slot mappings and combines raw margins before converting to a probability. Keep document order fixed and change only the short final label assignment. A lexical two-hop control selects the first document by BM25, then reranks the two endpoints with that document and the original question. Report gold first-hop recall, endpoint accuracy, the exact candidate path for hard routing, and complete support path when the two mixture terms are available. For first-hop selection, no annotation enters the model inputs. Use the original gold identities only to grade numeric decisions. Report family-cluster intervals conditional on the frozen checkpoint. Require a qualified native panel of at least 96 groups and 25 independent family units for the primary comparison. Use the signed endpoint accuracy change and archive the linked/nonlinked strata. Advance a mixed policy on improvement of at least **five points** over the hard route and a lower paired bound above zero. The selective policy must match every full mixture decision and skip at least 30% of requested alternative reads. Record warmed model-call time for the same observed branch execution, and report latency of the full direct prompt separately. [Fixture builder](../../scripts/prepare_kam_native_latent_routes.py) · [GPU evaluation](../../scripts/eval_kam_native_latent_routes.py)

The sealed HotpotQA panel has **100** original publisher-training questions with four globally disjoint passage titles per question. The prior exclusions left no selected development questions. Only **two** examples have a gold earlier passage that also names the foil endpoint, so the linked slice is descriptive. The two-slot candidates are nevertheless native documents and every foil path has its own verified link. The 2Wiki panel contains **128 pairs / 256 questions** covering **16** final relations. Its transfer results remain descriptive under the 25-family requirement. All mirrored prompts kept equal length, with maximum visible length **972** tokens on HotpotQA and **322** on 2Wiki. [Frozen panel fingerprints](../../results/nonlinear_qk_evidence_binding/native-latent-route-manifest.json)

## Native outcomes

| Metric | HotpotQA, 100 questions | 2Wiki, 256 questions in 16 relation families |
| --- | ---: | ---: |
| Gold earlier passage recovered | 87.00% | 96.09% |
| Direct endpoint | 78.00% | 67.97% |
| Lexical sequential endpoint | 50.00% | 91.80% |
| Hard route endpoint | 84.00% | 89.45% |
| Full mixture endpoint | 84.00% | 88.28% |
| Certified mixture endpoint | 84.00% | 88.28% |
| Certified alternative reads skipped | 81 / 100 | 242 / 256 |
| Full mixture p50 call total | 154.8 ms | 91.7 ms |
| Certified p50 replay of those calls | 98.7 ms | 60.1 ms |
| Hard route p50 call total | 97.6 ms | 59.8 ms |
| Direct p50 call time | 59.5 ms | 33.2 ms |

On HotpotQA the mixture–hard endpoint difference was **0.00 points [−4.00, 4.00]**. Its most probable explanatory paths matched both annotations on **77%**, versus **79%** for the hard route. On 2Wiki, hard routing led the mixture in endpoint accuracy and BM25 sequential led both. The 2Wiki relation families are below the minimum for the transfer gate. The stopping rule reproduced every full-mixture decision including ties. Across HotpotQA requests, its replay saved **36.29%** median paired call time versus mixture and did not qualify the mixture on accuracy. The timing excludes corpus search and uses the measured component calls. Initial GPU shards stopped at import before scoring. The successful rerun used the same inputs, prompt and stopping rule. [Aligned decisions and costs](../../results/nonlinear_qk_evidence_binding/native-latent-route-summary.json) · [Original GPU scores](../../results/nonlinear_qk_evidence_binding/native-latent-route-outcomes.json.gz) · [Scheduler accounting](../../results/nonlinear_qk_evidence_binding/native-latent-route-scheduling.txt)
