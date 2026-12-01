# E166 · Equal-information K1 coordinate intervention

**The dense gap replicated, and isotropic support coordinates widened it.** The native K1 value feature had 0.05037 nats higher early expected NLL than dense attention, with a paired 95% interval of [0.01011, 0.08362] and dense favorable in all three seeds. Changing only the online update coordinates to the 32 support weights added 0.02500 nats of early loss versus native values [0.00016, 0.07130]. Its late retained difference was +0.00743 [0.00040, 0.01919]. The observed closure fraction was −49.63%, missing the required 50% recovery. The development-selected native scalar setting matched the primary .50 step and .96 decay. [Held result](receipts/held.json) · [Frozen protocol](PROTOCOL.md)

| Held arm | Early expected NLL | Late retained expected NLL |
| --- | ---: | ---: |
| Within-K1 dense | 2.15326 | 1.83506 |
| Native value coordinates | 2.20363 | 1.91676 |
| Covariant support control | 2.20363 | 1.91676 |
| Isotropic support coordinates | 2.22862 | 1.92419 |
| Stock frozen logits | 2.29327 | 1.95624 |

Both coordinate arms have the same bias-free linear prediction class under the actual full-rank map, the same stock logits, and one 256-weight episode-local head. All three matrices had rank 32. The worst condition number was 9,244. Maximum float64 inverse feature error was 1.08×10⁻¹³. The analytic covariant probability and head errors were 4.44×10⁻¹⁶ and 3.55×10⁻¹⁵. The covariant control matched the native float32-derived output within 5.97×10⁻⁸ probability and 2.29×10⁻⁷ nats per observation. The direct native inverse error reached 3.23×10⁻⁵ within the preregistered rounding-amplification bound. [Development checks](receipts/development-summary.json) · [Held fidelity checks](receipts/held.json)

This isolates a change to the optimizer metric in an equivalent linear feature space. The measured loss increase applies to this support-coordinate metric, these frozen K1 checkpoints, and the generated streams. The E163 source and outcome commitments were preserved. [Original inputs and study links](design.json)

## Verification and replay

Python 3.11 and the standard library suffice for the package-only verifier.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

The offline numeric replay uses CPU, NumPy 2.4.6, PyTorch 2.10.0, the pinned KAM checkout, authorized original E163 source and receipts, and the six original checkpoint files. The E163 directory must contain its exact source, held result and original private development selection to verify the inherited commitments. Pass the original matched-acquisition manifest and the `K1-SEED/4096.pt` and `T1-SEED/4096.pt` files under the checkpoint root. The E166 replay regenerates development and held streams in separate processes, then compares all non-clock numerical fields. The development summary retains the original receipt digest and excludes its episode-level identity list. [Independent readback](receipts/independent-readback.json)

```sh
python3.11 -B "$PACKAGE/replay.py" \
  --e163-root "$AUTHORIZED_ORIGINAL_E163" \
  --checkout "$PINNED_KAM_CHECKOUT" \
  --checkpoint-root "$AUTHORIZED_MATCHED_DECODERS"
```
