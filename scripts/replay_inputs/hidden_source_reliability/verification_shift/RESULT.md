# Noisy verification reverses the held model ranking

The signed source gate wins when verification is reliable. Its advantage turns into a loss as audit signs become unreliable. On **3,072 new histories** of 28 reports each, using the same frozen models and latent histories throughout, the signed gate beats the GRU by **0.00631 [0.00423, 0.00840] nats per prediction** with clean audits. It trails the GRU by **0.00743 [0.00315, 0.01172]** when audit signs carry no information. Both endpoint directions agree across all five seeds. [Paired protocol](PROTOCOL.md) · [Noise figure](../../../../docs/demo/media/verification-audit-noise.png)

| Audit sign flip probability | Signed gate regret | Matched GRU regret | GRU minus signed, nats per prediction |
| --- | ---: | ---: | ---: |
| 0 | 0.01011 | 0.01642 | +0.00631 [0.00423, 0.00840] |
| 0.15 | 0.01140 | 0.01366 | +0.00226 [0.00108, 0.00345] |
| 0.30 | 0.01417 | 0.01217 | −0.00201 [−0.00400, −0.00001] |
| 0.50 | 0.01961 | 0.01217 | −0.00743 [−0.01172, −0.00315] |
| All audits withheld | 0.01090 | 0.01111 | +0.00021 [−0.00093, 0.00136] |

Regret is the excess expected log loss over the exact filter for that role. Both frozen models see identical emitted observations. The oracle also knows the observation law, including the error rate. The 0.30 interval nearly touches zero. The four tested levels leave the exact crossover unresolved. The withheld condition preserves all underlying histories and removes only audit observations. [Full intervals, per-seed and held-history uncertainty](summary.safe.json)

When half of the signs are flipped independently, their conditional likelihood becomes constant. Withholding them has exactly the same Bayes prediction on these histories. Feeding the random signs to the signed gate costs **0.00871** nats per prediction relative to withholding them. The GRU's corresponding penalty is **0.00106**. A deliberately misspecified oracle that treats the signs as clean pays **0.01344** nats. Even exact filtering can amplify misleading information when its observation model is wrong. This stress test diagnoses frozen behavior under an altered evidence channel. The learned readers had no indication of the new error rate.

The [quality-aware follow-up](../quality/RESULT.md) supplies the error rate and trains all readers on mixed audit quality. The signed readers then lead at the held error levels, and the explicit scaling rule guarantees invariance at chance.

## Reproduction

All five tasks in HiPerGator array **54318451** completed with exit 0:0 on UF DSI L4 GPUs. The same final checkpoints from the parent experiment were loaded after hash verification. Independent CPU checkpoints reproduce the paired gaps to within **0.000006** nats per prediction. The numeric archive seals both the parent fit receipts and the fresh panel. Run `python -B report.py rows.safe.json.gz summary.safe.json` and `python -B plot.py summary.safe.json verification-audit-noise.png`. The original CUDA worker adds the parent source folder to its module path and takes its sealed checkpoint directory. [CPU replay](cpu-summary.safe.json) · [GPU receipts](rows.safe.json.gz) · [Parent experiment](../RESULT.md)
