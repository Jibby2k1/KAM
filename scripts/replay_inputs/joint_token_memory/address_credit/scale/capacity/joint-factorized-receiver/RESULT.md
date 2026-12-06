# Joint training of the factorized receiver

The factorized receiver clears the registered next-token loss criterion at both decoder widths on both fresh sources. It improves the probabilities assigned by the receiver while recovering slightly fewer eligible tokens. The main measured gain comes from estimating the probability that the answer lies in the shortlist.

## Training and held evaluation

Each pair starts from the same sealed small dot-cache checkpoint, has the same 16 extra parameters, and sees the same 2,097,152 prediction targets in 2,048 continuation updates. The two widths have about 11.44M and 18.49M parameters. Ordinary next-token loss updates the decoder, selector and receiver. The matched control applies its correction to a global mixture and shortlist votes. The final step was fixed before evaluation, and the three seeds were paired.

Fresh FineWeb-Edu includes 65,536 targets across 512 new hosts. The Energy cohort includes 12,288 targets from 12 UK government research reports published in 2025. Source lock screened 610,380 candidate 32-token prefixes against 184,809,216 offsets from 25 same-tokenizer historical tapes and excluded 592 overlapping prefixes. The held receipt verifier binds checkpoint, tape and bank hashes and independently recomputes the paired decision. Registered advancement requires +0.003 nats/token and a positive lower bound from a paired group-and-seed 95% interval in every cell.

## Held results

| Source | Width | Factorized PPL | Matched mixture PPL | Original dot PPL | Original dense wide PPL | Eligible recovery, factorized / mixture | NLL gain in nats/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 192 | 270.54 | 272.41 | 279.84 | 499.49 | 31.27% / 31.62% | +0.00689 [+0.00495, +0.00888] |
| FineWeb-Edu | 288 | 253.16 | 254.98 | 262.83 | 473.86 | 32.05% / 32.25% | +0.00716 [+0.00524, +0.00910] |
| UK Energy reports | 192 | 276.70 | 280.25 | 287.55 | 1013.91 | 28.10% / 28.68% | +0.01275 [+0.00431, +0.02292] |
| UK Energy reports | 288 | 261.48 | 265.49 | 272.58 | 966.21 | 28.21% / 28.70% | +0.01519 [+0.00741, +0.02412] |

Eligible recovery uses targets with a causal occurrence that the original lexical cache missed. There are 28,971 eligible web targets and 4,988 eligible Energy targets across each matched comparison. The original dot and dense wide are archived references without the added continuation budget. The principal control is the parameter- and budget-matched mixture continuation. This is a matched small-model continuation result. It leaves from-scratch pretraining, classic capability transfer, and scaling to strong backbones open.

| Source | Width | Shortlist event gain | Conditional token gain |
| --- | ---: | ---: | ---: |
| FineWeb-Edu | 192 | +0.00603 [+0.00373, +0.00829] | +0.00086 [-0.00216, +0.00397] |
| FineWeb-Edu | 288 | +0.00654 [+0.00396, +0.00902] | +0.00062 [-0.00264, +0.00386] |
| UK Energy reports | 192 | +0.01483 [+0.00613, +0.02332] | -0.00208 [-0.01239, +0.00842] |
| UK Energy reports | 288 | +0.01334 [+0.00515, +0.02467] | +0.00185 [-0.00517, +0.00887] |

The two contributions sum to the total NLL difference in each cell. The conditional contribution remains unresolved on both sources at both widths.

## Archived causal replay

Resetting the learned receiver reverses the factorized arm's validation advantage at both widths. Applying each learned receiver to both frozen decoder-and-selector stacks then gives the following mean final-step gains on the same 32,768 archived validation targets per pair. Positive values favor the factorized readout within the specified stack. The interaction is the difference between the two gains.

| Width | Factorized-trained stack | Mixture-trained stack | Interaction |
| --- | ---: | ---: | ---: |
| 192 | +0.01233 | +0.00394 | +0.00839 |
| 288 | +0.01129 | +0.00344 | +0.00785 |

All six width–seed pairs yield a positive effect on both stacks. The effect is larger on the matching stack for every seed. This is an inference-time intervention on the readout. The interaction may come from the candidate shortlist, the decoder or the other frozen receiver inputs. The held result uses the intact models.

## Swapping the shortlist package

The follow-up moves selected token IDs and their attached vote weights together while holding the recipient's decoder logits, lexical cache scores and gate fixed. The experiment uses both exchange directions and both trained receivers on the same 32,768 archived validation targets. Identity patches and the shared initialization provide equality checks. Gains and losses on both-hit, both-miss and one-hit targets sum to the ordinary NLL change in each recipient.

Averaging across both orders of the intervention assigns **+0.00010** nats/token at width 192 and **−0.00046** at width 288 to the shortlist package. The remaining recipient state contributes **+0.00830** and **+0.00831** respectively. The two contributions add to the corresponding interactions from the complete crossover. The larger interaction therefore resides in the remaining inputs under this intervention. The replay leaves logits, lexical calibration and gate effects bundled together. The sum is an accounting of fixed saved predictors on archived text, and changes to training could alter both contributions.

The score trace used the native BF16 dot implementation. After continuation, around 5–7% of query-band pairs keep all their initial slots, while the average fraction retained is 75–77% nearby and 62–65% at a distance. The median initial score gap at the top-k boundary is zero. Consequently, the strictly separated margin certificate almost never applies here. Relative slot retention uses the implementation's actual selected sets, including its handling of ties. These statistics alone cannot distinguish changes in learned ranking from changes amplified by BF16 score ties.

[Aggregate causal replay and score traces](archival-mechanism.json) · [Lean stability bound](ShortlistBoundary.lean)

## Score precision accounts for most cutoff ties

We repeated the ranking from the exact same projected query and key vectors while changing only the dot score precision. The native path uses a BF16 dot result. The replay produces FP32 dot scores from the same vectors. The 64 archived validation windows, masks, checkpoints, and candidate counts stay fixed.

| Checkpoint | Band | BF16 cutoff ties | FP32 cutoff ties | Exact BF16–FP32 set agreement | Mean overlap |
| --- | --- | ---: | ---: | ---: | ---: |
| Initialization | Nearby | 73.07% | 1.31% | 32.29% | 91.50% |
| Initialization | Distant | 68.81% | 1.56% | 38.74% | 86.69% |
| Final | Nearby | 73.79% | 1.31% | 31.44% | 91.06% |
| Final | Distant | 69.59% | 1.51% | 37.44% | 86.45% |

The native score quantization contributes the bulk of the observed exact cutoff ties. A precision change often moves one or a few slots, even when most slots agree. These are fixed-input ranking diagnostics across two widths, three seeds and both arms. The replay did not score the receiver with the new ranks or measure held loss, speed, or training changes.

[Seed-level precision receipt](archival-precision.json) · [Replay source](trace_joint_precision.py)

## Reproduction

The cluster fit array was 54444409, the paired checkpoint seal was 54444685, the held array was 54444686, the independent aggregate was 54444687, and the archived crossover was 54445169 on UF HiPerGator. The historical checkpoints and source tapes are required to rerun the underlying fits. The local recomputation and the cluster aggregate agree. The maximum difference across 333 floating-point fields was 1.39 × 10⁻¹⁷. This directory publishes the registered design, code, aggregate receipt, archived checkpoint summaries and independent audit program. When supplied the grouped local receipts and source manifests, the audit recomputes all four decisions without needing the original source text.

[Training protocol](JOINT_FACTOR_PROTOCOL.md) · [Held aggregate](summary.json) · [Archived learning trajectory](archival-learning.json) · [Crossover trajectory](archival-crossover.json) · [Lean proof of shortlist stability](ShortlistBoundary.lean) · [Compiler and axiom audit](ShortlistBoundary.audit)
