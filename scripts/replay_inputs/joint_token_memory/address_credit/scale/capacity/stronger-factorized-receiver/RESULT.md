# Stronger-backbone receiver calibration and untouched benchmark reference

The factorized receiver misses the archived feasibility rule on SmolLM2-1.7B. It improves slightly over the untouched short-context base. The matched mixture performs better in each of the three paired seeds, and a train-selected lexical-only cache nearly matches the mixture. The larger backbone and geometric selector remain frozen throughout this comparison.

## Archived likelihood

Train both 16-parameter receivers on 131,072 targets from 946 host groups. Choose one shared pair of cache weights using training likelihood alone. The selected weights are 0.025 for lexical and 0.010 for global. Report only the fourth pass of the matched training schedule on 49,152 archived validation targets from 324 independent host groups. The originally registered feasibility criterion requires the factorized receiver to improve over both matched mixture and untouched short on average and in two of three seeds.

| Model | NLL | Perplexity |
| --- | ---: | ---: |
| Factorized receiver | 2.273316 | 9.7116 |
| Matched mixture | 2.272819 | 9.7067 |
| Lexical only | 2.272877 | 9.7073 |
| Untouched short (256) | 2.274465 | 9.7227 |
| Untouched full (1,023) | 2.151935 | 8.6015 |

The factorized receiver loses 0.000497 nats/token to the matched mixture. Membership loss accounts for 0.000313 of the penalty and conditional token loss for 0.000184. They add exactly to the total. The factorized receiver improves predictions on misses and gives up more likelihood on hits, averaged over all targets. The label oracle chooses the highest probability assigned to the actual target among factorized, mixture and lexical on each example. Its NLL is 2.268927. This shows potential for selective use under the frozen predictions. The oracle observes the target and is a diagnostic. The untouched full context is considerably stronger than every short-context arm. These are archived calibration results with no held transfer outcome.

## Untouched classic reference

The original locked item IDs were re-encoded with the verified SmolLM2 tokenizer. All three sets retain 512 items. An exact check matched zero of 102,220 candidate 32-token sequences against 1,016,832 offsets in the adaptation training tape. Shorter examples remain and are counted separately. Upstream pretraining exposure is unknown. These use the same benchmark subsets and answer rules as the earlier project studies, with original positions and left-padding masks. Each task checks invariance to edited padding.

| Metric | Short context (256) | Full context (1,023) |
| --- | ---: | ---: |
| LAMBADA exact greedy span | 69.92% | 69.73% |
| HellaSwag summed log likelihood | 51.37% | 51.17% |
| HellaSwag character-normalized | 68.95% | 68.55% |
| ARC-Easy summed log likelihood | 77.73% | 77.93% |
| ARC-Easy character-normalized | 70.12% | 71.09% |

These scores establish the untouched base reference for later paired comparisons. The learned receiver has yet to be evaluated on these tasks. The model is the pinned [SmolLM2-1.7B Apache-2.0 base](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71).

[Archived diagnosis](archival-diagnostic.json) · [Dose grid](archival-doses.json) · [Classic counts and source audit](classic-baseline.json)

## Why a helpful logit direction can overshoot

Let $p_i$ be the original probability of token $i$, $y$ the observed target, and $d_i$ the change in logit for token $i$. After adding the logit shift at scale $t$, the target gets probability $p_y e^{t d_y}/Z(t)$, where $Z(t)=\sum_i p_i e^{t d_i}$. Its negative log loss therefore changes by $\log Z(t)-t d_y$.

Write $\mu=\sum_i p_i d_i$. The same change is the sum of the first-order term $t(\mu-d_y)$ and the remainder $\log\sum_i p_i e^{t(d_i-\mu)}$. The remainder is nonnegative by convexity of the exponential. It is also the KL divergence from the original distribution to the shifted distribution. Adding one common offset to every logit gives zero loss change. Lean checks the exact additive split, nonnegativity and constant-offset case.

For three tokens with original probabilities $(0.50,0.30,0.20)$, take the middle token as the target and the logit direction $(0,2,4)$. The first-order term is $-0.60t$. The loss is minimized at $t=\log(2.5)/4 \approx 0.229$, dropping by about $0.070$ nats. At $t=1$, the first-order term is $-0.600$ and the remainder is $+1.213$, yielding a rise of $0.613$ nats. The third token grows quickly enough to overtake the target.

[Lean theorem](AdapterLogitCurvature.lean) · [Compiler and axiom audit](AdapterLogitCurvature.audit) · [Worked plot source](plot_adapter_curvature_example.py)

## Fresh final-state continuation

The factorized continuation misses the registered stronger-backbone criterion. Its loss advantage over untouched short context appears on the GAO reports, while the web cohort shows a loss. The mixture comparison remains unresolved on both cohorts. The lexical-only reference has lower loss than either learned receiver on both.

The three paired seeds start from the same frozen SmolLM2-1.7B base. Both receivers update 327,696 parameters over 262,144 ordinary next-token targets. The adapter-only component control updates the identical final-state adapter, with 131,072 trainable parameters and no readout. The final checkpoint was selected in advance. The held cohorts have 65,536 scored targets from 512 FineWeb-Edu hosts and 12,288 targets from 12 U.S. Government Accountability Office reports. The overlap screen found zero matches among 630,126 candidate 32-token sequences against 8,261,760 offsets in same-tokenizer project history. Separate pretraining exposure in the released model remains unknown.

The advancement rule requires at least 0.003 nats/token gain and a positive paired 95% lower bound against both matched mixture and untouched short in each source. Resampling preserves seed and group pairing. Positive values in the gain table favor factorized. An independent local implementation checks all loss and bootstrap fields against receipt lineages.

| Held source | Factorized PPL | Mixture PPL | Lexical PPL | Adapter only PPL | Untouched short PPL | Full context PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 9.7470 | 9.7462 | 9.6854 | 9.7605 | 9.7038 | 8.6241 |
| GAO reports | 7.9451 | 7.9432 | 7.8979 | 8.0990 | 8.0534 | 6.2778 |

| Held source | Control | Factorized gain (nats/token) | Paired 95% interval |
| --- | --- | ---: | ---: |
| FineWeb-Edu | Matched mixture | -0.000077 | [-0.000325, +0.000202] |
| FineWeb-Edu | Untouched short | -0.004441 | [-0.006626, -0.002279] |
| FineWeb-Edu | Lexical only | -0.006343 | [-0.007687, -0.005055] |
| GAO reports | Matched mixture | -0.000248 | [-0.000834, +0.000323] |
| GAO reports | Untouched short | +0.013537 | [+0.003146, +0.024393] |
| GAO reports | Lexical only | -0.005958 | [-0.010171, -0.002230] |

Against the matched mixture, the membership term loses 0.00242 nats/token on web and 0.00318 on GAO. Conditional token prediction gains 0.00235 and 0.00293, respectively. The differences nearly cancel. Among targets reachable by the causal memory and missed by the original lexical bank, recovery is 28.07% versus 28.44% on web and 31.73% versus 32.01% on GAO. Eligible denominators are 29,437 and 5,017 targets, respectively.

## Archived final-state geometry

Bypassing the final-state residual on the logits reduces archived validation loss by 0.00580–0.00596 nats/token across the three arm means. Bypassing it only on the selector query changes loss by at most 0.000009 nats/token in the arm means. These are fixed-checkpoint replays over 16,384 archived validation targets per seed.

The final factorized adapter moves the native hidden state by 1.90% of its norm on average. The corresponding logit shift contributes −0.00400 nats/token at first order and +0.00987 from the curvature remainder, for a +0.00587 change in native token loss. The matched mixture and adapter-only controls show the same pattern. The logit decomposition is exact in real arithmetic and reproduces the observed numerical loss change within the reported floating-point tolerance.

The final 32-dimensional output spans have mean squared principal cosine 98.69% across arms with the same seed, 21.55% for the same arm across different seeds and 1.56% for the isotropic reference in 2,048 dimensions. Each arm retains around 83% overlap between its first and second saved epochs. This measures similarity of the allowed residual directions. Same-seed runs share initialization and training order, so the comparison does not separate those sources of alignment. The span comparison does not explain the loss change by itself.

[Registered joint protocol](STRONGER_JOINT.md) · [Held aggregate](held-joint-summary.json) · [Archived causal and curvature measures](archival-joint-mechanism.json) · [Subspace statistics](adapter-output-subspaces.json)

## Adapted classic capability

All final paired continuation checkpoints are scored on the same 512 retokenized items per dataset as the untouched short baseline. The scorer reproduces the original untouched answer decisions and log likelihood per item. The variable-history reader masks padding, leaves unavailable slots empty, and verifies numerical parity with the original trained receiver on fully visible windows. Paired uncertainty resamples items and seeds. The retention interpretation is limited to these fixed panels and leaves smaller capability changes unresolved.

| Metric | Untouched short | Factorized | Matched mixture | Adapter only |
| --- | ---: | ---: | ---: | ---: |
| LAMBADA exact | 69.92% | 70.12% | 70.12% | 69.99% |
| HellaSwag summed | 51.37% | 50.91% | 50.85% | 50.78% |
| HellaSwag character-normalized | 68.95% | 68.82% | 68.62% | 69.01% |
| ARC-Easy summed | 77.73% | 77.02% | 76.89% | 76.76% |
| ARC-Easy character-normalized | 70.12% | 70.31% | 70.38% | 70.12% |

| Primary metric | Factorized change (percentage points) | Paired 95% interval |
| --- | ---: | ---: |
| LAMBADA exact | +0.195 | [-1.172, +1.562] |
| HellaSwag summed | -0.456 | [-1.497, +0.456] |
| ARC-Easy summed | -0.716 | [-1.758, +0.391] |

All primary paired intervals include zero against untouched short context. Factorized and mixture also remain unresolved on the primary panels. The ARC-Easy summed comparison between the two trained receivers has a lower confidence endpoint equal to zero.

## Selector learning with the native state fixed

This separate archived factorial freezes the pretrained Transformer and the residual adapter in every arm. It trains or freezes the geometric selector with each receiver, using the same order and 262,144 targets per seed and arm. Evaluation uses the same 16,384 archived targets per seed as the joint-run diagnosis, with 7,233 opportunities missed by the lexical cache but reachable in the broader history.

Learning the selector recovers 2.25 and 2.44 percentage points more eligible targets on average for the factorized and mixture receivers, respectively. It raises next-token loss by 0.000254 and 0.000261 nats/token compared with the fixed selector. Both learned and fixed variants remain above the training-selected lexical-only reference in NLL on this slice. These are archived means, and the NLL penalty is not a result on fresh text. The score suggests that finding extra copies of the target does not guarantee better probabilities for ordinary prediction.

[Adapted benchmark receipt](adapted-classic-summary.json) · [Selector ablation](archival-selector-ablation.json) · [Classic protocol](STRONGER_CLASSIC_ADAPTED.md) · [Archived selector protocol](STRONGER_SELECTOR_ABLATION.md) · [Empty-slot fallback proof](EmptyVisibleRead.lean)

## Scaling the fixed logit update

A second archived intervention keeps each trained shortlist and readout fixed while interpolating between untouched and adapter-adjusted vocabulary logits. Both sweep endpoints reproduce the earlier sealed scores. At one-eighth scale the factorized, mixture, and adapter-only arms improve by about 0.000302, 0.000302, and 0.000318 nats/token over their respective zero-update endpoints. Their full steps lose about 0.00580–0.00596 nats/token. The change in native vocabulary KL rises from roughly 0.000175 at one-eighth scale to 0.0099 at full scale.

The smaller step reduces the measured overshoot on the archived slice. The best tested means for either memory arm remain above the training-selected lexical baseline in NLL. This is a five-scale replay of fixed directions with the selector held constant, and it leaves the fresh comparison and its checkpoint unchanged.

[Replay protocol](STRONGER_LOGIT_RAY.md) · [Seed-level archived sweep](archival-logit-strength.json)

## Compressing the exact longer-context residual

We measure what a low-dimensional state could carry if the exact difference between the frozen short and full hidden states were supplied. Both projection bases are fitted to 65,536 archival training positions and tested on a separate 16,384 positions from 113 archived validation hosts. There is no label supervision in the bases. Native short and full NLL are 2.233900 and 2.106451 on these same evaluation batches.

| Rank | Recovered full-context advantage, Euclidean | Recovered advantage, weighted | Weighted gain over Euclidean (nats/token) | Paired host 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.97% | 4.95% | +0.00381 | [+0.00081, +0.00703] |
| 32 | 8.20% | 15.93% | +0.00986 | [+0.00534, +0.01422] |
| 128 | 30.13% | 42.20% | +0.01539 | [+0.00904, +0.02242] |

The weighted geometry retains less unweighted hidden residual energy. At rank 32 its share is 26.6%, versus 55.2% for ordinary PCA. It nevertheless recovers more of the next-token likelihood gap. Both methods use the true longer-context residual at evaluation, so the recovered fraction measures representation capacity with oracle access. A deployable memory must infer that residual using causal inputs.

### Why use a weighted logit metric?

For hidden error vector $e$ and frozen language-head rows $w_i$, the logit error is $z_i=w_i^\top e$. Let $p$ be the mean native token distribution on training examples and $\bar w=\sum_i p_i w_i$. The probability-weighted centered logit error is $\sum_i p_i((w_i-\bar w)^\top e)^2$. It equals the variance of $z$ under $p$ and is unchanged by adding a common offset to every logit. Lean verifies the variance identity, nonnegativity and common-offset invariance. This is a single metric at the train-average distribution, with a small isotropic ridge for invertibility.

Consider hidden residual variances 1 and 4. Four vocabulary rows are $(1,0),(-1,0),(0,1),(0,-1)$ with probabilities $(0.45,0.45,0.05,0.05)$. Ordinary rank-one PCA keeps the second direction. In the probability-weighted logit metric the two variances become $0.90$ and $0.40$, so rank one keeps the first direction.

[Paired compression statistics](archival-teacher-compression.json) · [Protocol](STRONGER_TEACHER_COMPRESSION.md) · [Lean weighted-metric proof](TeacherResidualMetric.lean) · [Axiom audit](TeacherResidualMetric.audit)

## From oracle compression to causal prediction

The rank-32 span learned by the factorized adapter recovers 3.67% of the native long-context likelihood gap when given the exact full-context residual. Across three paired seeds it improves on the norm-matched random subspace by 0.00237 [0.00042, 0.00421] nats/token. The complement retains most of the gain. The learned span contains 0.834% of the residual's squared length. This is an archived diagnostic on 16,384 positions per seed with 113 host groups.

A separate deterministic pilot predicts rank-32 residuals using only the short-context query and 12 earlier block summaries. The target is the teacher residual during fitting on 65,536 positions. At evaluation, the query-conditioned estimate has no teacher access. The held validation comparisons below use the same 16,384 positions and resample hosts jointly. Positive values indicate lower next-token loss for the query-conditioned estimate.

| Geometry | Update strength | Gain over untouched short | Gain over uniform memory | Gain over shuffled history |
| --- | ---: | ---: | ---: | ---: |
| Euclidean | 0.25 | +0.000084 [−0.000491, +0.000659] | −0.000053 [−0.000451, +0.000346] | +0.000027 [−0.000619, +0.000638] |
| Euclidean | 1.00 | −0.001737 [−0.002877, −0.000488] | +0.000281 [−0.000188, +0.000790] | +0.000495 [−0.000690, +0.001744] |
| Probability-weighted | 0.25 | +0.000182 [−0.000483, +0.000835] | +0.000087 [−0.000257, +0.000434] | +0.000844 [+0.000139, +0.001574] |
| Probability-weighted | 1.00 | −0.003609 [−0.005107, −0.002059] | −0.000028 [−0.000497, +0.000443] | +0.000779 [−0.000921, +0.002534] |

The predictor missed the prespecified joint criterion. At quarter strength, the weighted arm uses some information from the correct history, as measured by its pointwise shuffle contrast. Its gain over untouched short context is unresolved. At full strength both fitted predictors raise loss. The oracle compression result measures what the basis can carry, while this pilot measures what one pooled causal read can estimate. Further claims require a fresh source and a separately fitted predictor.

[Oracle span receipt](archival-teacher-span.json) · [Oracle protocol](STRONGER_TEACHER_SPAN.md) · [Causal predictor receipt](archival-causal-state.json) · [Causal protocol](STRONGER_CAUSAL_STATE.md)

## What happened when the reader could see order?

HPG job 54451607 compares five memory layouts with the same 384 readout features, rank-32 weighted teacher basis, ridge penalty, 65,536 archival fitting positions and 16,384 archival validation positions across 113 hosts. The short and full frozen models score 2.233900 and 2.106451 nats/token in the corresponding batches. Different memory layouts have different read lengths.

| Read | Quarter-strength gain over short (nats/token) | Full-strength gain over short (nats/token) | Reversal response relative to teacher |
| --- | ---: | ---: | ---: |
| Block means | +0.000182 [−0.000491, +0.000878] | −0.003605 [−0.005162, −0.002013] | ≈0% |
| Tagged block means | +0.000065 [−0.000568, +0.000716] | −0.003326 [−0.004936, −0.001701] | ≈0% |
| Tagged sub-blocks | +0.000072 [−0.000641, +0.000831] | −0.003219 [−0.004865, −0.001543] | 5.7% |
| Tagged tokens | −0.000049 [−0.000651, +0.000572] | −0.003412 [−0.004965, −0.001879] | 4.0% |
| Token bag | +0.000286 [−0.000369, +0.000952] | −0.003000 [−0.004597, −0.001336] | ≈0% |

Intervals resample hosts jointly. The last column divides the mean weighted length of the predicted change by that of the teacher change. Both order-aware readers miss the registered criterion. On 8,342 positions above the training-defined teacher response threshold, mean cosines are 0.0040 [−0.027, +0.035] for tagged sub-blocks and 0.0165 [−0.011, +0.045] for tagged tokens. The short states are exactly equal across edits. The 12 untagged block means agree to within 1.5×10⁻⁸. Correct order was sufficient to change the fitted estimates, but the measured changes rarely aligned with the teacher in this archived intervention.

### Why the tagged average forgets the swap

For two token values (x,y) and fixed position tags (a,b), ((x+a+y+b)/2) is the same after swapping the tokens. A bound moment (ax+by) changes by ((a-b)(x-y)). Lean checks the additive invariance and the nonzero product contrast when both differences are nonzero. It also checks the finite-cell squared-error identity for a finer observation with zero-mean residual in each cell. These are statements about a fixed representation and squared error. The HPG comparison measures fitted predictors and next-token loss.

[Aggregate receipt](archival-causal-order.json) · [Archived protocol excerpt](CAUSAL_MEMORY_IDENTIFIABILITY.md) · [Lean proof](CausalOrder.lean) · [Axiom audit](CausalOrder.audit) · [Interactive example](https://www.raulv.dev/KAM/research-archive.html#order-pooling-lab)

## Does a paired teacher objective learn the direction?

SmolLM2-1.7B is frozen. All three heads fit the same intact and reversed levels from 65,536 archival positions with the same 384 features and weighted rank-32 geometry. The correctly paired and different-host sham arms add the same penalty weight using different correspondence. HPG job 54452191 scored 16,384 archived validation targets across 113 hosts.

| Ordinary comparison | Correctly paired gain at quarter strength (nats/token) | Correctly paired gain at full strength (nats/token) |
| --- | ---: | ---: |
| Level-only training | +0.000359 [+0.000006, +0.000703] | −0.000226 [−0.000686, +0.000233] |
| Incorrectly paired training | +0.000406 [+0.000080, +0.000736] | +0.000034 [−0.000528, +0.000571] |
| Untouched short context | +0.000489 [−0.000137, +0.001108] | −0.002619 [−0.003931, −0.001274] |

The unseen rotation has 9,431 teacher-responsive positions. Correctly paired training changes mean cosine by +0.00163 [−0.00688, +0.00961] against level-only training and −0.00243 [−0.01120, +0.00648] against the incorrect pairs. On 8,342 responsive reversals, cosine changes are −0.00560 [−0.01448, +0.00255] and −0.00287 [−0.00999, +0.00396], respectively. The joint prespecified criterion fails. The quarter-strength likelihood differences between fitted heads are measured on unedited text. At this strength the gain over the untouched model remains unresolved.

The two squared level errors, averaged, equal the midpoint error squared plus one quarter of the squared error in the difference. The registered additional quarter-weight doubles the weighting on difference error while preserving the midpoint term. Lean verifies this identity coordinatewise. The calculation describes the fitting objective and makes no empirical claim about generalization.

[Aggregate receipt](archival-paired-teacher.json) · [Sealed protocol](PAIRED_RESIDUAL_TEACHER.md) · [Lean proof](PairedResidualLoss.lean) · [Axiom audit](PairedResidualLoss.audit)

## Does the frozen reader use history on independent reports?

The NASA Office of Inspector General holdout contains 6,144 next-token positions from 12 audits published in 2025 and 2026. Its 48 fixed-length windows use adjacent pages because too few individual pages met the source quota. All joins are in the earlier history, at least seven positions before the short input begins. The audit compared 23,529 candidate 32-token spans against 8,865,504 archival offsets and found zero exact matches. HPG 54452833 locked the source and 54452834 scored it after reproducing all eight archived likelihood arms.

| Intact context comparison | Gain (nats/token) | Paired 95% interval |
| --- | ---: | ---: |
| Full model over untouched short | +0.227044 | [+0.179126, +0.273362] |
| Full model over a different report prefix | +0.211664 | [+0.155114, +0.256176] |
| Full model over a different window of the same report | +0.110107 | [+0.068507, +0.152082] |
| Rank-32 exact residual over untouched short | +0.043431 | [+0.033150, +0.052767] |
| Paired reader at quarter strength over untouched short | +0.000661 | [−0.000723, +0.001880] |
| Paired reader at quarter strength over a fixed recency cache | +0.026253 | [+0.018581, +0.032942] |
| Paired reader at quarter strength over the same reader with another report prefix | −0.000488 | [−0.001329, +0.000334] |

The frozen rank-32 oracle captures 19.1% of the full-context gain with exact access to the longer-context residual. The causal fit misses the registered transfer criterion. It exceeds this particular fixed recency cache on ordinary text, while its gain over short is unresolved. On 978 targets repeated only in earlier history, its point difference versus the cache is −0.031589 [−0.068968, +0.001682] nats/token. The full strength reader loses 0.002923 [0.000492, 0.005515]. Intact and within-report intervals resample 12 reports. Cross-report intervals use five connected donor groups and so give limited precision for population claims.

[Aggregate receipt](nasa-natural-summary.json) · [NASA report provenance](nasa-natural-sources.json) · [Source protocol](NASA_NATURAL_TRANSFER.md) · [Scoring protocol](NASA_NATURAL_SCORING.md)

## Do contextual keys or contextual values improve the read?

In a separate archived test, HPG job 54453115 crosses tagged static embeddings with causal layer-6 states independently on the key and value sides. Four heads share 384 real input features, the frozen train-fit rank-32 teacher basis and identical fit and validation tapes. A future-input edit leaves prefix features exactly equal in the runtime fixture.

| Key representation | Value representation | Quarter-strength gain over short (nats/token) | Relative weighted error |
| --- | --- | ---: | ---: |
| Static | Static | −0.000049 [−0.000628, +0.000566] | 0.9885 |
| Contextual | Static | +0.000133 [−0.000519, +0.000805] | 0.9928 |
| Static | Contextual | −0.000458 [−0.001114, +0.000179] | 1.0151 |
| Contextual | Contextual | −0.000443 [−0.001054, +0.000169] | 1.0113 |

Relative error uses the zero predictor as denominator. None of the contextual heads meet the registered screen. For the fully contextual arm, the loss advantage of preserving the correct key and value together is −0.000385 [−0.001098, +0.000304] nats/token, with uncertain key and value contributions. Archive intervals pair recipient hosts under the fixed realized donors. The next-token comparison is limited to this extraction layer, the single-head read and the frozen checkpoint.

At a single scalar coordinate, a read contribution (wv) changes by (Delta w) times the average value plus (Delta v) times the average weight. Summing yields an exact separation for the weighted read. Doing both replacements only at the original state omits the interaction (Delta w Delta v). Lean verifies the identities. The figure’s right panel uses the corresponding symmetric average over the four measured replacement outcomes in loss space.

[Aggregate receipt](archival-contextual-history.json) · [Factorial protocol](CONTEXTUAL_HISTORY_READ.md) · [Lean key/value decomposition](KeyValueRead.lean) · [Axiom audit](KeyValueRead.audit)

## How much history helps when only one or two blocks are restored?

HPG job 54453500 exactly reproduces the intact, short and wrong-report outcomes on the same 6,144 previously scored NASA targets. From the same wrong-report prefix, restore each of six genuine blocks and all 15 pairs. Every context has the same number of tokens and the same short input. The intact history saves 0.211664 nats/token over the wrong-report background. The table divides each gain by this intact-context gain, with intervals resampling the five connected donor groups.

| Rule | One block | Two blocks |
| --- | ---: | ---: |
| Uniform choice, averaged over all actions | 22.3% [19.1%, 25.3%] | 41.1% [37.5%, 44.8%] |
| Overlap with visible recent tokens | 37.4% [33.5%, 40.3%] | 60.7% [54.1%, 67.5%] |
| Dot product from the short state | 31.1% [25.2%, 36.0%] | 51.6% [45.6%, 57.2%] |
| Best restoration chosen after seeing the target | 149.8% [142.2%, 165.4%] | 187.1% [177.1%, 210.3%] |

The most recent single block alone recovers 37.9% [31.1%, 45.1%]. This places the one-block overlap effect close to simple recency. The gold-token oracle scores each restoration on the very target used to choose it. Its advantage above 100% is a consequence of answer-aware selection among many edited contexts, and cannot establish sparsity or deployable model quality. Allowing the oracle to keep no blocks raises its point estimates to 151.3% and 189.1%.

Averaged across all two-block combinations, the pair improves by 0.007545 nats/token less than the sum of separate improvements [0.001206, 0.014147]. This is an average under the fixed donor background, so individual pairs may interact in either direction. Lean verifies the sign interpretation, the pointwise oracle inequality and the minimum regret for a shared action when two indistinguishable cases prefer opposite actions.

[Aggregate receipt](nasa-block-restoration.json) · [Protocol](NASA_BLOCK_RESTORE.md) · [Lean oracle and regret checks](RestorationOracle.lean) · [Axiom audit](RestorationOracle.audit)

## Can earlier prediction feedback replace static block selection?

HPG job 54453735 replays the same 6,144 targets and passes report-level parity with the previous restoration baselines. The feedback rule uses an eight-token half-life and chooses each action before observing its target. It requires the losses of every candidate on previous tokens, so it is causal in time and expensive in model calls.

| Budget | Fixed most-recent fraction recovered | Feedback fraction recovered | Gain over fixed recency (nats/token) |
| --- | ---: | ---: | ---: |
| One block | 37.9% | 50.5% | +0.02677 [+0.00816, +0.04423] |
| Two blocks | 65.7% | 71.0% | +0.01125 [−0.00594, +0.02813] |

Feedback also beats recent-token overlap by 0.02787 [+0.01099, +0.03625] with one block and 0.02171 [+0.01139, +0.03162] with two. Overlap itself is unresolved against fixed recency at both budgets. The feedback rule changes actions on 14.9% of eligible one-block steps and 22.5% of two-block steps. These five-connected-group intervals describe a replay on already evaluated reports. They do not estimate transfer or the performance of a practical single-pass controller.

For two feedback states receiving the same losses, their difference after (n) updates is the initial difference multiplied by (lambda^n), where (lambda) is the decay. A shift common to all contemporaneous losses also cancels from score differences. Lean checks these statements for the recurrence. The chosen action may still change near a tie even when the score change is small.

[Aggregate receipt](nasa-block-feedback.json) · [Protocol](NASA_BLOCK_FEEDBACK.md) · [Lean feedback state](FeedbackState.lean) · [Axiom audit](FeedbackState.audit)

## Does the selection gain survive with fewer feedback observations?

HPG 54454196 exactly reproduces the six original one-block controls and reuses the same 6,144 previously scored positions across 12 NASA reports. Each policy chooses one block. The feedback budget counts the action losses available to update the causal state after the target. All restricted procedures also see the shared short-context loss.

| Feedback policy | Observed blocks per step | Gain over fixed recency (nats/token) | Connected-group 95% interval |
| --- | ---: | ---: | ---: |
| Chosen block only | 1 | −0.018271 | [−0.041495, −0.002332] |
| Chosen block, 10% exploration | 1 | −0.020568 | [−0.037514, −0.008573] |
| Chosen block and a cycling probe | 2 | −0.008919 | [−0.028178, +0.010340] |
| Every candidate | 6 | +0.026767 | [+0.008160, +0.044196] |

All five exploration seeds lose to recency. The non-exploring chosen-only rule visits an average of 5.90 of the six blocks per window and changes actions on 11.4% of steps. The additional probe observes all six blocks over a window and still gives an unresolved gain over recency. The one-observation commissioning gate fails. These counts distinguish eventual coverage from knowing the comparative losses at the same time. They cannot identify the cause of the entire gap because the policies differ in which measurements they obtain and when.

Lean checks that a positive observed reward preserves preference over unobserved zero-score actions under the stated update. It also checks that inverse-probability weighting restores the one-observation reward vector in expectation when propensities are positive. Neither statement implies bounded variance, good likelihood, or rapid learning from partial feedback. The observed rules here use the frozen exponential update and are evaluated on previously scored text.

[Aggregate receipt](nasa-budgeted-feedback.json) · [Protocol](NASA_BUDGETED_FEEDBACK.md) · [Lean partial-feedback statements](PartialFeedback.lean) · [Axiom audit](PartialFeedback.audit)

### Why matched tokens matter when comparing losses

Suppose the recent block loses 1.0 nats on the first token and 1.5 on the second. An alternative with a true 0.2-nat advantage loses 0.8 and 1.3 on those tokens. Comparing the two second-token losses gives a 0.2-nat gain. Comparing the old reference loss of 1.0 with the later alternative loss of 1.3 instead suggests a 0.3-nat loss.

Lean verifies that a difficulty shift cancels in a same-token difference. Delaying one observation adds the change in the reference itself and the change in the common shift. Sampling the two actions at different times can therefore reverse their apparent ordering even when their true difference is constant. This statement concerns a matched difference. Detecting that mechanism in deployed memory requires the corresponding controlled comparison.

[Interactive worked example](https://www.raulv.dev/KAM/research-archive.html#matched-feedback-lab) · [Lean proof](MatchedFeedback.lean) · [Axiom audit](MatchedFeedback.audit)

## Which feedback budgets transfer to House committee reports?

HPG 54454651 locks 24 House committee reports and 12,288 scored tokens, with 12 reports in each half of 2026. The source audit compared 32,499 exact 32-token candidate prefixes against 8,913,168 earlier offsets, including the NASA tape, and found zero matches. HPG 54454652 replays the same one-block policies, observation budgets, eight-token half-life and exploration seeds, with no fitting or tuning on the new publication series.

| Frozen feedback rule | Gain over fixed recency (nats/token) | Paired 95% interval |
| --- | ---: | ---: |
| Chosen block only | +0.003568 | [−0.024559, +0.030789] |
| Chosen block with 10% exploration | −0.002477 | [−0.025520, +0.018601] |
| Chosen block and one cycling probe | +0.033252 | [+0.010304, +0.055185] |
| All six candidate losses | +0.064638 | [+0.040490, +0.090410] |

Every policy predicts with one restored block. The one-probe rule beats fixed recency in both calendar halves by point estimate. Its difference from visible token overlap is −0.007024 [−0.021580, +0.004583]. Only full feedback beats overlap with a resolved effect, at +0.024362 [+0.015504, +0.034330]. Neither one-observation procedure passes the fixed recency criterion. The all-action rule replicates its gain against fixed recency on the independent source and preserves the computation cost of scoring every candidate.

On intact text, native short and full losses are 1.814074 and 1.578811 nats/token. The ordinary likelihood denominator contains no edited views. Native full beats the wrong-report context by 0.227568 [0.190336, 0.265570]. Interventions resample 12 connected report pairs. The House report series is distinct from NASA audits and earlier federal collections, with GovInfo acting as a shared distributor for different publication types.

[House transfer aggregate](crpt-feedback-transfer.json) · [Report provenance](crpt-feedback-sources.json) · [Frozen source and scoring protocol](CRPT_FEEDBACK_TRANSFER.md)

## Does matching the two losses on the same token help?

On the previously scored NASA panel, HPG 54454860 exactly replays fixed recency, rotating probe, token overlap and full-feedback outcomes. At each token both anchored variants choose one block, then observe the most recent block and one alternative for their post-target update. The same-token policy uses the two losses directly. The delayed policy uses the preceding most-recent loss as its reference, with the current one used at initialization. Both have the same two-observation budget.

| NASA paired comparison | Gain (nats/token) | Connected-group 95% interval |
| --- | ---: | ---: |
| Same-token anchor over fixed recency | +0.013250 | [+0.000609, +0.023396] |
| Same-token over delayed anchor | +0.021046 | [+0.010127, +0.028103] |
| Same-token anchor over existing cycling probe | +0.022169 | [+0.005256, +0.036511] |
| Same-token anchor over all-action feedback | −0.013516 | [−0.021302, −0.004760] |

The measured contrast standard deviation is 0.715 for the same-token rule and 3.157 for the delayed rule. The policy trajectories differ, so this dispersion comparison is descriptive rather than a variance decomposition at fixed actions. Periodic additional exploration gives an unresolved advantage over recency at the same budget. The paired comparison supports a benefit from synchronous losses on the revisited NASA reports and leaves source transfer and actual inference cost open.

[NASA matched-anchor aggregate](nasa-anchored-feedback.json) · [Protocol](NASA_ANCHORED_FEEDBACK.md) · [Lean proof and drift example](MatchedFeedback.lean)

## Does the same-token comparison replicate on House reports?

HPG job 54455155 applies the unchanged NASA anchor and delayed rules to the sealed House tape. The rules were fixed before the original House feedback outcomes were opened. This is a separate-source replication of the anchor experiment on already scored House report controls, with exact report-level parity for short context, recency, overlap, cycling probe and all-action feedback. It uses 12,288 positions, 24 reports and 12 connected donor pairs.

| Same-token anchor comparison | Gain (nats/token) | Paired 95% interval |
| --- | ---: | ---: |
| Over fixed recency | +0.036381 | [+0.019580, +0.054858] |
| Over previous-token anchor | +0.027715 | [+0.014732, +0.040621] |
| Over same-budget cycling probe | +0.003129 | [−0.006282, +0.015390] |
| Over visible-token overlap | −0.003896 | [−0.024937, +0.013839] |
| Over all-action feedback | −0.028257 | [−0.047251, −0.014493] |

The predeclared replication checks against recency and the delayed anchor pass. The matched-timing effect is positive in both calendar halves by point estimate. The same-token rule has uncertain differences from cycling and overlap and trails all-action feedback. This establishes transfer of the timing comparison under frozen restoration. Observation count measures the number of feedback losses supplied and does not give realized latency, memory, or single-pass cost.

[Cross-collection replication aggregate](crpt-anchored-feedback.json) · [Sealed replication protocol](CRPT_ANCHORED_REPLICATION.md)

## Cached streaming fidelity and cost

HPG 54455388 ran the BF16 SDPA feedback rule causally with lazy native caches on four previously scored House windows. The trace agrees with the dense policy on 407 of 512 actions (79.5%), below the 95% gate. Mean policy loss changes by −0.00639 nats/token and absolute differences between same-action cached and dense observation scores average 0.03232 nats/token, with a 0.11715 95th percentile. The lower aggregate loss does not repair the action-parity failure.

| Trace on one RTX 6000 | Cached fixed recency | Cached matched feedback |
| --- | ---: | ---: |
| Model calls | 512 | 1,024 |
| Input positions processed | 4,092 | 24,361 |
| Positions in first cache fills | 3,584 | 21,944 |
| Extra already-observed catch-up positions | 0 | 1,417 |
| Observed wall time, seconds | 4.60 | 9.38 |
| Peak incremental allocated GPU memory, MiB | 247.7 | 1,208.2 |

The first fills dominate the counted work of this implementation. The comparison includes separate branch processing, host control flow and cache mutation. It is a native parity and cost check on four edited-prefix windows, with no steady-state serving inference.

[Causal trace aggregate](crpt-anchored-stream.json) · [Fidelity protocol](CRPT_ANCHORED_STREAM.md)

## Does common precision restore cached routing fidelity?

HPG job 54455588 completed on one RTX 6000. It compares dense and cached scores for the same action and target on two previously scored House windows (256 decisions). Within each row the dense and cached policies use the same weights and arithmetic. The FP32 math row uses a lossless conversion of the loaded BF16 weights to FP32 for computation and TF32 is disabled.

| Arithmetic | Cached and dense choices agree | Same-action mean absolute error (nats/token) | Cached minus dense NLL (nats/token) | Fidelity screen |
| --- | ---: | ---: | ---: | --- |
| BF16, default SDPA | 191/256 (74.6%) | 0.028118 | −0.002153 | Missed |
| BF16, forced math | 206/256 (80.5%) | 0.027377 | +0.019297 | Missed |
| FP32, forced math | 256/256 (100%) | 0.00000272 | −0.00000013 | Passed |

Under forced FP32 math, the maximum measured same-action deviation is 0.0000191 nats/token. Changing the backend alone at BF16 does not reach the predeclared 95% action agreement. Across arithmetic regimes, the FP32 dense policy agrees with the default BF16 dense policy on 195/256 (76.2%) of actions. Thus the observed repair is parity between two FP32 math executions. This small mechanics study supports a role for numerical precision and leaves efficient BF16 routing and large-sample deployment fidelity unresolved.

[Precision audit](crpt-stream-precision.json) · [Protocol](CRPT_STREAM_PRECISION.md)
