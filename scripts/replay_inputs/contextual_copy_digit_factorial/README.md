# E132 · Digit order and the final readout

We fit four matched post-SiLU rotary T4 layouts to ask whether the familiar-lag preference in [E126](../contextual_copy_delay_address/README.md) follows the low digit or whichever digit is last. The two direct layouts let the final digit carry the readout. The two neutral layouts move both digits ahead of a neutral readout. All four retain the same final read position, history, required earlier copy event, token multiset and eight withheld digit pairs. Five paired seeds share initial weights, training sequence, labels and optimizer settings across the 63,248-parameter models. [Prospective design](DESIGN.md) · [Source and input locks](execution-lock.json)

At each novel code, calibration independently selects the strongest familiar rival within equally sized, fixed same-low and same-high pools. The confirmation body bank never informs those choices. Coupling measures the mean probability assigned to the candidate lag’s literal symbol minus the independent 12.5% expectation. D is same-low minus same-high coupling. R is [D(low-last) − D(high-last)]/2. Positive R means the later digit has a stronger association with a corresponding familiar lag.

| Layout of the last three tokens | Known exact | Known requested minus strongest wrong | Novel exact | Novel same-low minus same-high |
| --- | ---: | ---: | ---: | ---: |
| Neutral, high, low | 47.14% | +6.91 pp [2.06, 14.10] | 13.59% | +24.59 pp [17.83, 32.29] |
| Neutral, low, high | 41.62% | +2.87 pp [−1.35, 9.93] | 17.70% | −11.72 pp [−14.77, −9.56] |
| High, low, neutral | 21.50% | −0.57 pp [−0.88, −0.26] | 20.46% | −0.26 pp [−0.97, 0.18] |
| Low, high, neutral | 21.85% | −0.67 pp [−1.03, −0.31] | 20.54% | −0.49 pp [−1.70, 0.22] |

**Registered outcome: unresolved.** Only the neutral–high–low layout passed both competence conditions. The reversed direct layout missed the 3 pp known-code gap and positive lower interval requirements. Both neutral-readout layouts missed the known-code accuracy and margin floors. Every directional finding below is descriptive. [Confirmation and seed-level outcomes](receipts/confirmation/result.json)

The direct order contrast was +18.15 pp [14.89, 21.37] and favored the digit in the readout position in every seed. The neutral order contrast was +0.11 pp [−0.05, 0.37]. The interaction was +18.04 pp [14.88, 21.08]. Averaging all eligible familiar lags within classes preserved the two direct directions, +10.65 pp and −9.66 pp. This supports an observed change in output preference under the direct-input permutation. Poor neutral capability prevents attributing the contrast to a particular readout, attention or residual mechanism. [Confirmation profiles](receipts/confirmation/lag-means.json)

Candidate distances have disjoint support by construction. In this codebook a shared high digit yields a rival 1–7 positions away, and a shared low digit yields one 8–31 positions away. Both arm permutations preserve the same candidate pool and the same distances. The class labels and distance cannot be uncoupled within an arm, and a same-distance class comparison is unavailable. Counts and coupling by distance category remain in the confirmation receipt. [Input geometry and rival pools](receipts/manifest.json) · [Calibrated choices](receipts/calibration/rivals.json)

## Replay

The public verifier checks all source and receipt hashes, the twenty matched fit receipts, 100 checkpoint pins, 960 calibration selections, crossed contrast arithmetic at the seed level, distance-category support and every registered decision. The archived package carries aggregate profiles and receipts. Exact accuracy and bootstrap computation require the full fit and forward replay.

```sh
package=scripts/replay_inputs/contextual_copy_digit_factorial
python3.11 -B "$package/verify_public.py"
```

For the numeric replay, point `PARENT` at the retained E123 source and frozen input root, `PRIOR` at the E126 source and frozen input root, and `GEOMETRY` at the [pinned upstream stage](../contextual_qk_geometry/README.md). Fresh scratch paths `WORK` and `WAVE` must be outside this repository. Both prior runs are used to verify exact body disjointness. The factorial builds fresh weights using the inherited model source and no pretrained checkpoint. Python 3.11, NumPy 2.4.6 and Torch 2.10.0 reproduce the reported CPU protocol.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
common=(--parent "$PARENT" --prior "$PRIOR" --geometry "$GEOMETRY" --work "$WORK")
python3.11 -B "$package/digit_factorial.py" freeze "${common[@]}"
python3.11 -B "$package/digit_factorial.py" wave "${common[@]}" --workers 2 --run-log "$WAVE"
python3.11 -B "$package/digit_factorial.py" calibration "${common[@]}"
python3.11 -B "$package/digit_factorial.py" confirmation "${common[@]}"
python3.11 -B "$package/verify_factorial.py" "$WORK"
```

The independent freeze reproduced eight input files and the manifest byte for byte. Twenty fits finished with a two-worker cap, at 281.57 s elapsed and median 24.44 s process CPU during training per fit. Calibration and confirmation used one worker, at 63.52 and 80.07 s elapsed. Each performed 5,120 B64 calls with 15,728,640 token visits. Timing includes the recorded host load and is descriptive. Generated bodies, per-example outputs and model tensors stay in scratch. [Verification receipt](receipts/independent-verification.json)
