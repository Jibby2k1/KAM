# Small-prime acquisition gate for Fourier interventions

This generated CPU study asks whether two parameter-matched readers first learn a reusable modular addition rule at prime 31. Each paired seed uses its own split of literal unordered operand pairs into 347 fit, 74 development and 75 final groups. Include both orders of each non-diagonal group within the same split. At evaluation, a group is correct only when all its orders are correct.

The wide dot decoder has 15,424 parameters and the learned-bank decoder 15,457. Each fit uses 6,144 AdamW steps and the same 786,432 supervised targets as its pair. The wider decoder starts its extra outward columns at zero, and the learned bank starts with a zero gate. Common parameters and input orders match. The acquisition gate requires at least two paired seeds in which both arms reach 90% grouped development accuracy at updates 4,096 and 6,144 and at least 99% grouped fit accuracy at the endpoint.

| Seed | Wide dot development groups at 4,096 → 6,144 | Learned bank development groups at 4,096 → 6,144 | Endpoint learned bank minus wide dot |
| --- | ---: | ---: | ---: |
| 104531 | 12 → 15 / 74 | 11 → 24 / 74 | +12.16 pp |
| 104537 | 6 → 10 / 74 | 0 → 3 / 74 | −9.46 pp |
| 104543 | 2 → 4 / 74 | 3 → 3 / 74 | −1.35 pp |

All six runs reached 100% strict fit accuracy by the endpoint. The first two seed pairs reached 99% by the sampled age of 1,024 and the third at 2,048. Zero pairs passed the sustained development gate. An independent check reloaded all six checkpoints and exactly reproduced their endpoint fit and development metrics. Final features and targets remain sealed, and the Fourier attenuation comparison has no measured effect.

The CPU runs use two threads per fit and overlap within paired seeds. Median training-plus-metric throughput was 144,685 labels/s for wide dot and 117,844 for the bank. The ranges were 62,492–147,711 and 56,918–118,263. The independent prime-13 toy verified the analytic arithmetic rule, the known Fourier projection and equal displacement. Those timings and fixtures establish local feasibility at the tested scale.

Five of six development trajectories improved between the last two measured ages, with strong variation across seeds. The prior larger-prime controlled coverage result gives a more direct reason to prioritize a fresh higher-coverage experiment. A new lock would reserve common development and final groups before allocating two different fit coverages at matched label exposure. A fixed longer endpoint could also test whether the late slopes persist. Preserve this finite-exposure negative and its sealed split. [Larger-prime coverage evidence](../../../docs/research/LEARNING_DYNAMICS.md#ld03-e003--vary-pair-coverage-and-order-independently)

## Verify

The standard-library verifier checks the protocol, exact source and fit-receipt pins, execution boundary, and strict grouped endpoints.

```bash
python3 -B scripts/replay_inputs/modular_smallprime_fourier/verify_negative.py
```

The archived CPU scripts retain their exact original scratch-layout contract. On Python 3.11 with PyTorch 2.10 and the pinned public model source, run `fit_study.py preflight` in an empty staged scratch directory, `fit_study.py train --index` for indices 0 to 5, and `fixture_intervention.py` before `intervene.py gate`. `replay_endpoints.py` checks only the local fit and development endpoints. The final stage requires a passing fit decision and fit-only direction seal. No stored weights, final samples or final evaluations are published. [Count-only decision receipt](../../../results/general_benchmarks_evidence_loss/ld-modular-smallprime-fourier-acquisition.json)
