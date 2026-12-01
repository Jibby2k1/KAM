# Known-sign controls under a shared anchor error

The earlier four-repeat experiment showed that disagreement across target observations misses an anchor sign error shared by every repeat. This generated follow-up adds four scalar controls per family. Their known signs and distinct coordinate references come from a separate input channel, while all four control errors share one scalar draw after polarity and gain normalization. The control and target decision interfaces receive geometry and scalar measurements. Target truth is used only to score the resulting decisions. [Earlier repeated-view study](../anchor_family_calibration/README.md) · [Frozen protocol](protocol.json)

All three methods use the same four target observations per view and the same angular eligibility gate. Plain control majority requires at least three of four signed votes. The certified method requires three of four matching votes whose declared error intervals exclude zero. Both abstain on ties. The two control methods each add four scalar products per eight-view family, or half a control product per target view, and require no extra target observations.

The fresh panel contains 1,536 families and 12,288 views. The inherited shared target sign error affects 334 families and 2,672 views. In that subset the target gate accepts 2,266 views in all matched stress modes. The table gives wrong accepted views over accepted views.

| Control reference condition in affected families | Four repeats | Plain majority | Certified majority |
| --- | ---: | ---: | ---: |
| All four trustworthy | 2,266 / 2,266 | 0 / 2,266 | 0 / 2,266 |
| One wrong control with honest bounds | 2,266 / 2,266 | 0 / 2,266 | 0 / 2,266 |
| Two wrong controls with honest bounds | 2,266 / 2,266 | 0 / 0 | 0 / 0 |
| Three wrong controls with honest bounds | 2,266 / 2,266 | 2,266 / 2,266 | 0 / 0 |
| All four share the same silent wrong reference | 2,266 / 2,266 | 2,266 / 2,266 | 2,266 / 2,266 |

The certified arm preserved all decisions on unaffected views. It made zero accepted errors among views satisfying both its true target-radius and control-margin premises in each scenario. In the silent shared-reference case, every affected family violated the declared control error bounds and none met the true control premise. [Count-only result](../../../results/general_benchmarks_evidence_loss/ld-generated-known-sign-control-majority.json)

The healthy control signals were generated with enough amplitude to certify all honest healthy controls under the declared shared perturbation. The stress changes how many controls meet the deterministic premise and whether telemetry reports an invalid reference. These are generated ready-vector results with independent reference information and perfectly dependent control noise. They leave semantic reference validity, natural calibration, and encoder costs to separate experiments. [Deterministic known-sign proof](../known_sign_controls/README.md)

## Replay

The original and second executions produced byte-identical calibration and count receipts on Python 3.11.18 and NumPy 2.4.6. Calibration used 192 disjoint nominal families per seed and froze the rank and scales before holdout generation. [Calibration seal](calibration.json) · [Replay receipt](independent-replay.json)

```sh
python3 -B scripts/replay_inputs/known_sign_control_majority/verify_public.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3.11 -B scripts/replay_inputs/known_sign_control_majority/run.py \
  --output "$NEW_RESULT" --seal "$NEW_CALIBRATION"
```
