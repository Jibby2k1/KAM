# Can explicit evidence selection improve a sparse adapter?

The previous matched continuation optimized next-token prediction on PG-19 with a Flash teacher. It reduced perplexity by about 0.5% under protected inference relative to Flash training, and the retrieval effects were inconclusive. This experiment isolates the effect of adding labels for which passage supplies the endpoint evidence. [Prior continuation](SPARSE_ADAPTER_RECOVERY.md)

## Locked experiment

- Cross Flash and all-layer protected training with evidence loss enabled and disabled. Use the same three frozen Llama top-four linear adapter checkpoints, the same four trainable adapter modules, and the same AdamW optimizer, seed-specific order, 128 updates, and peak learning rate of \(8\times10^{-5}\). Each step trains on the final 256 next-token targets in the same 4,096-token PG-19 window and uses the same 0.5 forward-KL term on sixteen positions from the original Flash teacher.
- Each step also presents the same 4,096-token question in both endpoint orders. The choices use the annotated endpoint support and a native HotpotQA foil. Train with \(0.25\) times the mean A/B cross-entropy across the two orders. Controls process the same two presentations and run the same backward graph with weight zero. Every arm processes 524,288 PG-19 input tokens and 1,048,576 evidence input tokens.
- Select 64 linked and 64 unlinked training questions from HotpotQA publisher training shard zero. Fingerprint the train split, ordered inputs, individual question wording, and passage identities. Exclude reserved IDs, duplicate wording, and heldout document IDs. Also exclude normalized heldout passage titles and body fingerprints from the supplied frozen pools and the original contexts of heldout replication questions.
- Check three training updates in each of the four seed-731201 arms. Verify match of initial weights and exposures, finite gradients, distinct evidence-on and control weights after the pilot, and a common pinned GPU type. Evaluate only the fixed last update after all training arms finish. Use the same frozen inference kernels, both Flash and protected, for each trained checkpoint.

## Endpoints and decision

The primary endpoint is the paired gain in 8K mirrored accuracy on the 256-question HotpotQA panel for evidence on versus control when both train and evaluate with protected attention. The criterion is a gain of at least five percentage points, a paired 95% interval above zero, and a positive direction in at least two seed pairs. Also compare the effect of the evidence loss in the Flash-trained arms at the same evaluation runtime. An interaction isolates whether the loss helped protected training in particular.

Report the full crossover at 4K and 8K on the 128-question MuSiQue and 128-question first HotpotQA panels. The disjoint 256-question HotpotQA replication is scored at its locked 8K width. Report linked and unlinked strata, signed mirrored margins, both-orders accuracy, PG-19 perplexity and training throughput. Intervals resample questions by family and books by book, conditional on the three frozen seeds. Any PG-19 perplexity cost should be reported alongside the retrieval effect. [Independent HotpotQA fixture](HOTPOT_8K_BUDGET_REPLICATION.md)

The A/B objective supervises endpoint choice. An improvement can come from better use of early evidence, improved local passage comparison, or both. A controlled follow-up can remove the earlier bridge with a length-matched background substitution and measure whether the learned gain survives.

## Verified properties of the evidence loss

Let \(m_A,m_B\) be the gold-minus-foil logit margins in the two presentations. The benchmark succeeds when \(m_A+m_B>0\). Cross-entropy in each presentation is \(\ell(m)=\log(1+e^{-m})\). If the mirrored choice is wrong or tied, \(e^{-m_A}e^{-m_B}\ge1\). Positivity and the arithmetic–geometric mean inequality then give \((1+e^{-m_A})(1+e^{-m_B})\ge4\). The mean pair loss is therefore at least \(\log 2\), with equality achievable when both margins are zero. Summing gives a finite-panel bound on the error count from the summed pair loss.

1. **Representation.** Any deterministic score of the retained state must fail one of two opposite strict evidence bindings if the retained states coincide across the corresponding presentations. The assumption concerns the full state at the readout. Earlier layers can propagate information from an omitted block into that state.
2. **Transfer.** If the signed margins may drift by at most \(\epsilon_A,\epsilon_B\), a source margin sum strictly above \(\epsilon_A+\epsilon_B\) certifies the target choice. Applying this result to new data requires justified drift bounds.
3. **Convergence.** The free scalar margin has derivative \(-1/(1+e^m)\). With a constant positive step size, exact gradient descent on this scalar loss eventually exceeds any finite margin. The theorem isolates the increase in confidence driven by the objective. The shared adapter uses a different parameterization, combined losses and AdamW, so its convergence is an empirical question.

Lean 4.23.0 and Mathlib v4.23.0 checked all nine public theorems with warnings treated as errors. [Proof source](EvidenceLoss.lean) · [Compiler and axiom audit](../../results/general_benchmarks_evidence_loss/lean-verification.txt)

## HPG result and decision

**The prespecified 8K HotpotQA endpoint passed.** With protected attention in training and inference, evidence labels raised mirrored accuracy from **48.57% to 67.58%**, a **19.01-point gain [13.54, 24.48]** on 256 fresh questions. The three paired gains were +26.17, +15.23 and +15.62 points. The linked gain was +15.36 points and the unlinked gain was +22.66. Raw both-orders accuracy also rose, from 15.49% to 32.42%. It requires both individual presentations to be right and is stricter than the signed mirrored score.

Evidence supervision also helped the Flash-trained, Flash-evaluated control, from **46.74% to 80.21%** (+33.46 points [27.47, 39.19]). At fixed protected inference, the evidence-label gain was 5.08 points larger after protected than Flash training, with interval [−0.78, +10.81]. Under fixed Flash inference the interaction was −1.69 points [−5.21, +1.82]. The observed recovery supports endpoint supervision across the two runtimes. The strongest fresh accuracy still came from the supervised Flash arm.

The protected-trained and protected-evaluated adapter also improved mirrored MuSiQue by 16.93 points at 4K and 8.59 at 8K. PG-19 perplexity for that arm rose from 11.8016 to 11.8435 at 4K and from 11.8679 to 11.9220 at 8K. The locked experiment measures evidence choice with the passages supplied and evaluates language modeling separately. Earlier-bridge substitutions and direct block-hit audits distinguish learned passage comparison from changed evidence use.

![Paired accuracy gains for evidence supervision across both training runtimes at fixed protected inference](../../results/general_benchmarks_evidence_loss/evidence-effect.png)

Control and evidence arms saw the same ordered inputs within seed. The result includes all four pilot tasks, 12 fits and 12 held-out evaluation tasks. Each evaluated checkpoint was the last update. All four cells used the same NVIDIA RTX PRO 6000 model. Raw margins, all stratum effects, interval data and run fingerprints are available below.

A subsequent lexical control recovered 75.78% on the fresh 8K HotpotQA panel from just the question and endpoint text, and 92.97% with the earlier passage. The same control reached 58.59% on MuSiQue with earlier text, below supervised Flash at 77.34%. [Lexical control and interpretation](ENDPOINT_SHORTCUT_BASELINE.md)

A length-matched earlier-bridge edit retained a 36.81-point supervised protected advantage on the 8K HotpotQA diagnostic. That model’s increased earlier-bridge sensitivity on 8K MuSiQue remains uncertain. [Intervention and margin transfer](EVIDENCE_LOSS_MECHANISM.md)

The fixed protected checkpoint transferred positively at 4K and negatively at 8K on disjoint 2Wiki. [2Wiki length interaction](EVIDENCE_LOSS_TWOWIKI_TRANSFER.md)

## Held-out retrieval

| Panel | Context | Train | Inference | Questions | Control | +Evidence | Paired effect, pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 4K | Flash | Flash | 128 | 61.72% | 93.49% | +31.77 [+24.22, +39.58] |
| HotpotQA | 4K | Protected | Flash | 128 | 62.50% | 90.36% | +27.86 [+20.83, +35.16] |
| HotpotQA | 4K | Flash | Protected | 128 | 43.49% | 82.29% | +38.80 [+30.73, +46.88] |
| HotpotQA | 4K | Protected | Protected | 128 | 44.01% | 85.42% | +41.41 [+32.81, +49.74] |
| MuSiQue | 4K | Flash | Flash | 128 | 73.96% | 89.84% | +15.89 [+9.19, +22.92] |
| MuSiQue | 4K | Protected | Flash | 128 | 75.52% | 84.90% | +9.38 [+3.59, +15.38] |
| MuSiQue | 4K | Flash | Protected | 128 | 60.16% | 81.77% | +21.61 [+12.34, +31.01] |
| MuSiQue | 4K | Protected | Protected | 128 | 58.07% | 75.00% | +16.93 [+7.75, +25.98] |
| Fresh HotpotQA | 8K | Flash | Flash | 256 | 46.74% | 80.21% | +33.46 [+27.47, +39.19] |
| Fresh HotpotQA | 8K | Protected | Flash | 256 | 46.61% | 78.39% | +31.77 [+26.30, +37.24] |
| Fresh HotpotQA | 8K | Flash | Protected | 256 | 48.70% | 62.63% | +13.93 [+7.55, +20.31] |
| Fresh HotpotQA | 8K | Protected | Protected | 256 | 48.57% | 67.58% | +19.01 [+13.54, +24.48] |
| HotpotQA | 8K | Flash | Flash | 128 | 44.01% | 79.43% | +35.42 [+27.60, +43.49] |
| HotpotQA | 8K | Protected | Flash | 128 | 43.23% | 78.91% | +35.68 [+28.12, +43.23] |
| HotpotQA | 8K | Flash | Protected | 128 | 50.52% | 68.49% | +17.97 [+9.38, +26.31] |
| HotpotQA | 8K | Protected | Protected | 128 | 48.70% | 73.96% | +25.26 [+18.75, +31.77] |
| MuSiQue | 8K | Flash | Flash | 128 | 55.73% | 77.34% | +21.61 [+12.24, +30.77] |
| MuSiQue | 8K | Protected | Flash | 128 | 57.03% | 65.62% | +8.59 [+1.04, +16.15] |
| MuSiQue | 8K | Flash | Protected | 128 | 47.14% | 61.20% | +14.06 [+5.43, +22.74] |
| MuSiQue | 8K | Protected | Protected | 128 | 45.83% | 54.43% | +8.59 [+0.79, +16.28] |

## Fresh 8K HotpotQA by stratum after protected training

| Cohort | Inference | Questions | Control mirrored | +Evidence mirrored | Control both orders | +Evidence both orders | Mirrored effect, pp [95% CI] | By seed, pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | Flash | 256 | 46.61% | 78.39% | 8.07% | 38.67% | +31.77 [+26.30, +37.24] | +39.45, +29.69, +26.17 |
| Linked | Flash | 128 | 40.36% | 70.05% | 3.65% | 31.51% | +29.69 [+21.87, +37.50] | +39.06, +23.44, +26.56 |
| Unlinked | Flash | 128 | 52.86% | 86.72% | 12.50% | 45.83% | +33.85 [+26.30, +41.67] | +39.84, +35.94, +25.78 |
| All | Protected | 256 | 48.57% | 67.58% | 15.49% | 32.42% | +19.01 [+13.54, +24.48] | +26.17, +15.23, +15.62 |
| Linked | Protected | 128 | 41.41% | 56.77% | 10.16% | 24.74% | +15.36 [+7.55, +23.18] | +24.22, +9.38, +12.50 |
| Unlinked | Protected | 128 | 55.73% | 78.39% | 20.83% | 40.10% | +22.66 [+14.84, +30.73] | +28.12, +21.09, +18.75 |

## Held-out PG-19 perplexity

| Context | Train | Inference | Control | +Evidence | Relative PPL change |
| --- | --- | --- | --- | --- | --- |
| 4K | Flash | Flash | 10.6714 | 10.6982 | +0.25% |
| 4K | Protected | Flash | 10.6992 | 10.7294 | +0.28% |
| 4K | Flash | Protected | 11.8560 | 11.8873 | +0.26% |
| 4K | Protected | Protected | 11.8016 | 11.8435 | +0.36% |
| 8K | Flash | Flash | 10.4382 | 10.4680 | +0.29% |
| 8K | Protected | Flash | 10.4630 | 10.4973 | +0.33% |
| 8K | Flash | Protected | 11.9213 | 11.9669 | +0.38% |
| 8K | Protected | Protected | 11.8679 | 11.9220 | +0.46% |

## Training cost on RTX PRO 6000

| Train | Objective | Median input tokens/s | Max allocated GiB |
| --- | --- | --- | --- |
| Flash | Control | 9,271 | 31.25 |
| Flash | Evidence | 9,201 | 31.25 |
| Protected | Control | 7,923 | 31.26 |
| Protected | Evidence | 7,847 | 31.26 |

Slurm completed pilots in job 53233192 and training in 53233192 and 53233455. Held-out scores came from 53233192, 53233456, 53235979, 53250078, 53251994 and 53253449. The two UF-DSI evaluation jobs, 53233456 and 53253449, used the same RTX PRO 6000 GPU class as the Bala jobs. The training rate counts PG-19 and the two evidence-prompt inputs and excludes evaluation.

[Replay summary and endpoint decisions](../../results/general_benchmarks_evidence_loss/summary.json) · [All 24 underlying fit and score receipts](../../results/general_benchmarks_evidence_loss/outcomes.json.gz) · [Frozen evidence-training manifest](../../results/general_benchmarks_evidence_loss/evidence-manifest.json) · [Replay code](../../scripts/summarize_kam_evidence_loss.py) · [Plot code](../../scripts/plot_kam_evidence_loss.py)
