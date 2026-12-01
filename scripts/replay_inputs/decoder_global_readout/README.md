# E183 · Certified global readouts improve frozen predictions without a resolved route–dense gap

The early route-minus-dense expected loss difference was +0.00544 nats [−0.01788, +0.03273]. The retained difference was +0.01609 [−0.00246, +0.03415]. The prespecified early dense advantage and the two-window equivalence decisions both missed. The retained dense noninferiority criterion passed. The intervals resample episodes across the same three frozen checkpoints. [Held results](receipts/held-outcome.json) · [Protocol](PROTOCOL.md)

| Frozen-input predictor | First 16 after redraw | Last 16 with no redraw |
| --- | ---: | ---: |
| Route PCA4 correction | 2.18959 | 2.08292 |
| Dense PCA4 correction | 2.18415 | 2.06683 |
| Stock frozen logits | 2.22230 | 2.10865 |
| Exact switching count | 1.13266 | 0.48063 |

Both 32-weight corrections passed the registered early absolute-gain threshold against stock logits. Route improved by 0.03271 nats [0.01736, 0.04944] and dense by 0.03815 [0.01170, 0.06593]. On retained episodes the corresponding gains were 0.02573 [0.00956, 0.04661] and 0.04182 [0.02014, 0.06381]. The switching-count reference uses the declared source law and observed prefix. It remained substantially ahead of both fitted feature readouts.

The fit used 192 episodes and the exact soft target distribution of each transition, with a fixed `1e-4` ridge and identical correction capacity. An independent 64-episode dev panel audited support without selecting weights or hyperparameters. Held used 128 fresh episodes. All 18 feature streams were rank four by eigendecomposition and direct SVD. The largest computed fit gradient norm was `3.634e-10`, and the largest calculated empirical ridge objective error was `6.603e-16`. The latter uses the strong convexity bound on the computed float64 gradient. The independent replay regraded the same sealed weights, independently recomputed the stationarity residuals, and checked all 42 held metric contrast intervals. [Fit summary](receipts/fit-development-summary.json) · [Independent readback](receipts/independent-readback.json)

This intervention measures supervised global linear correction of both frozen representations together with their common stock logits. It does not isolate the cause of a difference from previous online studies. Training episodes, case identities, fitted matrices and model weights remain private.

## Verify and replay

Run `python3 -B verify_public.py` to verify aggregate decisions, objective certificates, rank, and source hashes. The unchanged `run_e183.py` supports `dev` then `held`. Its authorized replay uses the original one-thread CPU runtime and source bindings through the E181/E179/E173/E166/E169/E163 study roots and the frozen K1 decoders, with the published E173 package and private E173 PCA map seal. Run `verify_independent.py` after both stages to regrade the same parameter seal independently. The aggregate summary removes fit and dev identities and preserves the exact private qualification digest.

For an isolated offline replay, invoke `python3.11 -B replay.py --archive-root "$AUTHORIZED_E183_ROOT"` using the original Python 3.11.18, NumPy 2.4.6 and PyTorch 2.10.0 environment. The wrapper reads authorized already pinned dependencies through the original adjacent study layout and uses a temporary output root. It compares all non-clock fit and held aggregate fields and exact fitted-weight and held-set commitments. It also checks the independently regraded results without updating the original study.
