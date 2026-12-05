# Candidate detection accounts for almost all early pointer learning

On the frozen fully independent-label fits, every raw baseline predicted exactly the table majority on the exhaustive unbalanced panel. Their predicted probabilities were also close to the fraction of positive values. Swapping two opposite values lets the correct answer change while the overall count stays fixed. The networks still followed the majority. [Fixed diagnostic](COUNT_PROTOCOL.md)

## Divide the learning signal into two parts

Let $V$ be the set of four value tokens and $g$ the correct token. The probability of assigning attention to $g$ is the product of the total probability of reaching $V$ and the conditional probability of choosing $g$ inside $V$. The two contributions to negative log likelihood add.

| Widened dot with position supervision | Loss from missing the value tokens | Loss from choosing inside the value tokens |
| --- | ---: | ---: |
| Initialization | 2.76908 | 1.40904 |
| 64 updates | 0.00440 | 1.39873 |
| 256 updates | 0.00104 | 1.38922 |
| 1,024 updates | 0.00025 | 1.38791 |
| 4,096 updates | 0.00008 | 1.38646 |

Values are nats per input, averaged over the three fixed seeds on the held 64-token checkerboards. The flat four-slot reference is $\log 4 \approx 1.38629$. In these fits, the learned system has almost entirely removed the first cost. The remaining loss is essentially that of choosing uniformly among values. Lean 4.23.0 verifies the product-to-sum identity and the conditional log-loss floor for a uniform true slot. [Lean source](CountLoss.lean) · [Axiom audit](count-lean-verification.txt)

## The answer head follows global prevalence

At the final checkpoint, the six architecture-by-objective means have just **0.00058–0.00090 nats** of excess answer loss over the count-only reference on the unbalanced panel. The models agree with majority on every individual unbalanced input across the final checkpoints of all 18 fits. Changing the query while holding the table fixed changes answer probability by about **0.05–0.09 percentage points** RMS across conditions. No fit correctly answers both endpoints of the count-preserving swap on the unbalanced slice. On balanced checkerboards, the average signed margin movement across conditions ranges from **−0.00108 to +0.00180 logits**, close to the zero change from a count-only model. These are descriptive frozen-checkpoint diagnostics on generated inputs.

UF DSI L4 tasks **54309437_0–2** finished with exit code 0:0. Archived example digests match the main held receipts, and answer NLL replays those measurements within $10^{-7}$ nats. The portable aggregate is split by seed, model, objective and checkpoint. [Aggregate results](count.safe.json.gz) · [Scoring source](count_probe.py)
