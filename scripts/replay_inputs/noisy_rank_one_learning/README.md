# Fixed-exposure rank-one learning after one wrong comparison

Two generated observation graphs have 32 training comparisons, four observations at each of 16 vertices and 18 common held cross-group comparisons. Both are connected. Their target separating cuts have sizes two and four. Each of 24 paired teacher seeds produces two worlds with opposite held signs. One observed bit is flipped in each noisy world. This gives the two-edge graph identical noisy inputs in its two worlds. [Exact robustness theorem and census](../robust_sign_cut_lean/README.md)

| Graph and labels | Exact decoder, fair held score | Random Adam at 2,000 | Spectral start at update 0 | Spectral Adam at 2,000 |
| --- | ---: | ---: | ---: | ---: |
| Two-edge bridge, clean | 100% | 50.00% | 100% | 100% |
| Two-edge bridge, one wrong label | 50% | 50.00% | 50% | 50% |
| Four-offset graph, clean | 100% | 78.59% | 100% | 100% |
| Four-offset graph, one wrong label | 100% | 80.09% | 100% | 100% |

The exact decoder resolves every held sign on the four-offset graph under the allowed error. It leaves all 864 bridge-noise comparisons undetermined and abstains. The two identical noisy input worlds reproduce all saved factor states exactly and have opposite held targets. The listed learner accuracies are strict. All fractionally scored oracle rows reflect the fixed fair convention for abstention.

The prespecified graph-by-noise interaction for random-start Adam is **+1.50 [−10.42, +13.43] points**. It misses the joint +5-point and positive-interval criterion. The spectral start has 100% held accuracy on the noisy four-offset graph before training. Its final advantage over random starts is **+19.91 [10.76, 29.40] points**. Random starts close some of the initialization-time difference. This generated comparison therefore separates the effect of changing what the comparisons determine, the starting procedure and the measured optimizer trajectory.

The source archive bundles the unchanged E524 optimizer and freezes the 24 new seeds and paired resampling. [Prospective](PROSPECTIVE_E567.md) · [Exact local aggregate](generated-v1.safe.json) · [Source archive](E567_SOURCE.tar.gz)

HiPerGator CPU job **53929921** reproduces all 40 strict accuracy, tie and observed-sign metric rows and every paired interval with exactly the same observation and initialization digests. NumPy 2.3.2 on HiPerGator and 2.4.6 locally give a largest displayed objective difference of 6.11 × 10⁻⁸. [HiPerGator aggregate](hpg-replay.safe.json) · [Cross-machine check](replay-verification.safe.json)

```sh
shasum -a 256 -c E567_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B noisy_e567.py --output /fresh/generated.safe.json
```
