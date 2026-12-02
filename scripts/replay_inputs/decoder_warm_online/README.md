# E185 · Global warm starts modestly improved online loss and left the dense gap

On 128 fresh episodes, the E183 initialization reduced early expected loss in both PCA4 readouts. The improvements fell short of the registered 0.02-nat minimum. The zero-start dense lead replicated, and the warm route still trailed both dense online comparators. The cross-feature recovery criteria failed. [Protocol](PROTOCOL.md) · [Held outcome](receipts/held-outcome.json)

| Comparison in nats | First 16 after redraw | Last 16 without redraw |
| --- | ---: | ---: |
| Warm route minus zero route | −0.00937 [−0.01369, −0.00548] | −0.00047 [−0.00078, −0.00022] |
| Warm dense minus zero dense | −0.00699 [−0.00991, −0.00430] | −0.00071 [−0.00102, −0.00041] |
| Zero route minus zero dense | +0.03273 [0.02397, 0.04175] | +0.04603 [0.03791, 0.05386] |
| Warm route minus warm dense | +0.03034 [0.02090, 0.03972] | +0.04627 [0.03808, 0.05410] |
| Warm route minus zero dense | +0.02336 [0.01315, 0.03333] | +0.04556 [0.03746, 0.05338] |
| Gap interaction | −0.00239 [−0.00541, +0.00060] | +0.00025 [−0.00014, +0.00062] |

Early absolute expected loss was 2.10082 warm route, 2.11020 zero route, 2.07048 warm dense, 2.07747 zero dense, 2.13575 frozen initialized route, 2.15171 frozen initialized dense, 2.17897 stock, and 1.07246 exact switching count. Retained loss and expected accuracy are in the held receipt. Both warm arms passed the retained noninferiority check relative to their respective zero starts.

Each online arm used exactly 32 episode-local weights and the same labels and strictly causal predict-then-update rule. The only within-feature change was the initial head. That head carries the separate E183 soft-supervised fit, and the equal online work excludes that prior fit's cost. Initial predictions matched their frozen controls, all six held feature streams had rank four, and unseen suffix, padding and pending-label fixtures passed. The independent checker recomputed all 154 held contrast intervals using an alternative explicit update. The greatest aggregate discrepancy was `4.45e-16`. The result describes this frozen prior, generated law, fixed projections and online update. [Admission](receipts/pre-held-summary.json) · [Independent regrade](receipts/independent-readback.json)

## Verify and replay

Run `python3 -B verify_public.py` to verify hashes, rank, custody and conclusions. The package excludes source rows, fixture identities and fitted matrices.

Use the pinned one-thread CPU Python 3.11.18, NumPy 2.4.6 and PyTorch 2.10.0 environment for authorized replay. The original `decoder_warm_online_e185` archive must be next to the exact E183 and ancestor roots and state described by their replay packages. The offline wrapper stages only temporary outputs, uses the original E183 fitted-weight commitment, and compares all non-clock fields. The independent verifier includes an exact copy of the E183 regrader as `verify_independent_e183.py` for its source-law and metric helpers.

```sh
python3.11 -B replay.py --archive-root "$AUTHORIZED_E185_ROOT"
```
