# Chronological decay misses the pretraining advancement rule

Four matched byte pretraining arms use the same sixteen-byte historical prefixes. The mean gives each byte equal weight. Chronological decay weights recent bytes more heavily with retention 0.80. The shuffled control assigns the same weights to different lags. The stop-gradient control has the same chronological forward score and suppresses gradients through the source prefix while preserving the value-embedding path. Each arm has the same trainable parameter count, retrieval bank, decoder initialization and training targets. Each of the three paired seeds consumes 1,048,576 labeled bytes.

| Previously opened text | Target bytes | Chronological vs mean | Chronological vs shuffled | Chronological vs prefix stop-gradient |
| --- | ---: | ---: | ---: | ---: |
| WikiText publisher test | 290,912 | +0.00080 | +0.00141 | +0.00091 |
| Second WikiText | 57,344 | +0.00109 | +0.00191 | +0.00106 |
| Earlier Gutenberg | 32,768 | +0.00205 | +0.00176 | +0.00087 |
| Earlier Federal Register | 32,768 | −0.00127 | +0.00199 | −0.00085 |
| Later books and essays | 32,768 | +0.00127 | +0.00194 | +0.00025 |
| Later Federal Register | 32,768 | −0.00146 | +0.00108 | −0.00122 |

Positive values are nats saved per byte. The primary 0.002-nat margin, paired document interval and seed criteria had to hold against both mean and shuffled weights. No cohort advances. Earlier Federal Register's unrounded gain against shuffled weights is 0.001994 and its gain against the mean is negative. The effect of withholding the source-prefix gradient changes sign across corpora and seeds. On these GPU runs it reduces realized optimizer-loop time from 12.85 to 8.69 seconds on average, before validation or data staging.

![Conditional document intervals and intervals that also resample training seeds for the three ordered-state contrasts](../../../../docs/demo/media/ordered-state.png)

Document intervals condition on the three trained models. The sensitivity analysis resamples paired seeds and documents together, and all 18 sensitivity intervals include zero. This reanalysis reveals how much an interval can narrow when training variability is held fixed. The three seeds supply a limited sample of that variability.

At inference, reversing the same chronological lag weights changes loss by less than 0.00011 nats per byte in every cohort. Its largest resolved effect is a small improvement on the earlier Federal Register panel. Removing the whole source score at inference usually improves this trained arm slightly. The findings are consistent with a training-time effect that varies by architecture and seed. They do not establish an order-sensitive inference mechanism. [Full causal and likelihood tables](result.json) · [Seed and document sensitivity](seed-sensitivity.json)

## What the recurrence guarantees

With constant retention a, two states receiving the same input have separation multiplied by |a| on each update. For a fixed input t and a unequal to one, the equilibrium is t/(1−a). Under a shared later sequence, the separation decays as |a| raised to the number of updates. These Lean statements concern the finite scalar state, and the checked prefix fixture connects its finite scan to the implemented weighted sum. They do not extend to convergence of the tied decoder and retrieval system. [Proof](PrefixDynamics.lean) · [Axiom audit](prefix-dynamics-lean-verification.txt)

## Reproduction

Use the same pinned byte train and earlier held tapes as in the [joint source-context pilot](../RESULT.md) and [its independent confirmation](../fresh/RESULT.md). Put the parent and native pretraining code on PYTHONPATH, run the fixed training steps, then the seal and GPU assessment. Capture the independent source-record and order-reversal shams from the same weights. The local aggregate replays byte for byte. All 27 success receipts used HPG (26 Turin L4 tasks and one CPU seal), with zero Bala GPUs. [Protocol](ORDER_PROTOCOL.md) · [Sealed budgets](run/QUALIFIED.json) · [Slurm receipts](hpg-receipts.txt) · [Replay digest](CPU-REPLAY.txt)
