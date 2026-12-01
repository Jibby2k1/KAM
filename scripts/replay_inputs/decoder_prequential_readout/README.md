# E163 · Prequential residuals on frozen decoder features

**The within-K1 route feature missed the promotion gate.** Its early post-switch expected NLL was 2.24861 nats versus 2.20410 for the online dense attention feature from the same K1 forward. The route-minus-dense gap was +0.04451 [0.00991, 0.07100] nats, with zero of three seeds favoring the route. On late retained episodes the difference was +0.08007 [0.02520, 0.11651]. The same frozen stock logits, 32-dimensional readout interface, 256 episode-local weights, .50 step size and .96 decay apply to both paths. [Held outcome](receipts/held-outcome.json) · [Protocol](PROTOCOL.md)

| Main held arm | Early expected NLL | Late retained expected NLL |
| --- | ---: | ---: |
| K1 route residual, online | 2.24861 | 1.90231 |
| Same K1 dense attention, online | 2.20410 | 1.82223 |
| Frozen K1 | 2.28762 | 2.05107 |
| Matched T1 dense attention, online | 2.26359 | 1.82418 |
| Frozen T1 | 2.34834 | 2.06410 |
| Exact Bayesian permutation count | 1.14933 | 0.47023 |
| Uniform | 2.07944 | 2.07944 |

The route improved late retention versus its own frozen K1 by 0.14876 nats. Its early improvement of 0.03901 nats had a paired interval spanning zero. Higher noise and later switches independently preserved the within-K1 ordering. The exact Bayesian count reference knows each generated panel's declared prior and noise and reads the same causal prefix. It serves as a strong task-conditional reference. Repeated input symbols inform later predictions, and statistical intervals resample episodes rather than individual predictions. Late retained NLL uses the last 16 predictions only in episodes without a scheduled redraw. [All contrasts and scope counts](receipts/held-outcome.json)

## Checks and custody

The design was sealed before development generation. Development alone selected the shared update. The held process then generated 192 main, 128 noise-shift, and 128 timing-shift episodes from disjoint seeded domains. Each lookup used the unchanged six checkpoint artifacts from the original matched small decoder study. Inputs in the scored runs had equal native width 80 and no padding. Replaced future tokens and right-side padding left earlier feature taps and stock logits bitwise unchanged. A label mutation preserved predictions up to that label's reveal. Subset dynamic programming matched independent enumeration over all 40,320 permutations within 1.5×10⁻¹⁴ absolute probability. All numeric outcome fields were reproduced exactly in a separate held readback. [Design seal](receipts/design-lock.json) · [Development summary](receipts/development-summary.json) · [Readback](receipts/independent-readback.json)

This package contains the exact preregistered protocol, design, evaluator and independent enumerator, plus aggregate custody receipts. The development summary omits individual generated-episode commitments and preserves the digest of the original selection artifact. Checkpoint weights and episode arrays remain in authorized input custody. The completed result concerns the specified fixed feature taps, native-width generated Markov episodes, and matched online update.

## Replay

The standalone verifier uses Python 3.11 and the standard library.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The numerical replay uses Python 3.11, NumPy 2.4.6, PyTorch 2.10.0 on CPU, the original matched decoder source checkout, and a separately authorized directory holding the six checkpoint files. Supply a directory that has its matching original `manifest.json` and each `K1-SEED/4096.pt` and `T1-SEED/4096.pt`. The replay checks the source and checkpoint digests and regenerates development and held streams in separate processes. Exact comparisons disregard runtime and the fresh file digest that binds timing in the regenerated development receipt.

```sh
python3.11 -B "$PACKAGE/replay.py" \
  --checkout "$PINNED_KAM_CHECKOUT" \
  --checkpoint-root "$AUTHORIZED_MATCHED_DECODERS"
```
