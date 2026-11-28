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
