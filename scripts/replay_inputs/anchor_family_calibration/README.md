# Calibrate angular decisions across families

The previous angle guarantee assumes a valid radius for each observed vector. Here, a calibration panel has clean and noisy counterparts. For each presentation, take the largest observed vector displacement divided by its fixed role weight. For each family take the maximum of these eight presentation scores. Calibrate on 192 independent family maxima. For a 5% target, use rank 184 out of 192. Under exchangeability with the next family, the probability that at least one of its true vectors falls outside its radius is at most $9/193$. Because a wrong certificate requires at least one missed radius, the same argument bounds the marginal probability of a certified error somewhere in a new family. Error among accepted decisions is a separate quantity. [Split conformal rank argument](https://arxiv.org/abs/2107.07511) · [Exact conditional angular certificate](../angular_dot_certificate/README.md)

On the first generated held-out panel, pooled calibration covers **89.27%** of complete families and **95.59%** of individual rows. Calibration of one row per family covers **90.25%** of families and **96.08%** of rows. Family maxima cover **95.76%** of complete families and accept only **32/98,304** individual rows. Family maxima improve family containment by **6.49 points** relative to pooling and miss the eight-point gain gate. An unobserved sign error in all anchor views violates nominal calibration. Under that stress family maxima still certify four incorrect rows out of 23 acceptances. [Original grouped comparison](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-family-calibration.json)

## Estimate each presentation's scale from repeated observations

Use variance across independently perturbed observations of the same factors to estimate the per-presentation scale. Divide each exact calibration displacement by its observed scale, then take the same family maximum and rank. Use the first observation as the actual prediction input. Two or four observations require one or three additional observations, respectively. Calibration and held-out families remain disjoint. [Locked repeated-view study](replicated/protocol.json)

| Nominal 5% setting, six held-out seeds | Full family containment | Individual accepted decisions | Wrong accepted decisions |
| --- | ---: | ---: | ---: |
| Global radius | 96.15% | 4 / 73,728 | 0 |
| Two observations | 95.64% | 57,750 / 73,728 | 0 |
| Four observations | 96.51% | 62,073 / 73,728 | 0 |

When both the real radii and the disagreement proxy rise by **1.8×**, the standardized scores match on the same groups. Complete containment stays at **96.51%** for four observations and acceptance falls from **84.19% to 37.09%**. In the shared anchor-identity error panel, every repeated observation carries the same wrong anchor in the affected families. The disagreement proxy misses that change. Four observations accept **62,065** cases, including **12,794** wrong decisions, or **20.61%** of the accepted set. No certified mistakes occur when all simultaneous vector bounds hold. [Fresh repeated-input results](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-replicate-calibration.json)

The study illustrates how to calibrate random perturbation magnitude when the required repeated observations are available. Detecting a shared source or identity error requires an independently informative check. Encoder runtime and real-data calibration remain separate measurements. Both simulations reproduce byte for byte from their pinned code on the original local NumPy environment.

~~~sh
python3.11 -B scripts/replay_inputs/anchor_family_calibration/global/run.py \
  "$GLOBAL_RESULT" "$GLOBAL_SEAL" scripts/replay_inputs/anchor_uncertainty_angles/run.py
python3.11 -B scripts/replay_inputs/anchor_family_calibration/replicated/run.py \
  "$ADAPTIVE_RESULT" "$ADAPTIVE_SEAL" scripts/replay_inputs/anchor_uncertainty_angles/run.py
~~~
