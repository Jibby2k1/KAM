# Which amplitude gains survive matched fit loss?

Most of the fixed-update advantage shrank after the two heads reached the same fit loss. The clearest exception was early in learning with both factors in the query. At fit negative log-likelihood (NLL) 0.50, doubled SiLU scored **36.28%** held strict quartet accuracy against **26.39%** for ordinary SiLU, a paired gain of **+9.90 points [5.82, 13.76]**. The corresponding held NLLs were 0.51185 and 0.51202. At the next target, 0.25, the same-update strict gain of +10.50 points shrank to +0.13. Ordinary quadratic's corresponding gain of +6.12 points changed to −4.17. [Registered fixed-update results](GAIN_RESULTS.md) · [Matched-loss receipt](matched-fit-loss.safe.json)

![Three plots show equal-update and matched-fit-loss changes in held strict accuracy for SiLU and quadratic, plus held NLL under twice the nuisance scale](../../../docs/demo/media/query-amplitude-fit-loss.png)

[Figure PDF](../../../docs/demo/media/query-amplitude-fit-loss.pdf) · [Plotting code](plot_matched_fit_loss.py)

## Standard held quartets

The SiLU contrast compares a doubled even term with its usual amplitude. The quadratic contrast compares its usual even-term amplitude with half that amplitude. Positive strict differences favor the larger term. Positive NLL differences indicate higher loss for the larger term. Strict accuracy counts a quartet when all four signed margins exceed the frozen $10^{-9}$ threshold. NLL averages the logistic loss over individual views. Similar average losses can therefore coincide with different numbers of fully correct quartets.

| Fit NLL | Factor placement | Larger even term | Pairs | Same-update strict Δ (pp) | Matched-fit strict Δ (pp) | Matched-fit held NLL Δ |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.50 | Colocated | Doubled SiLU | 12 | +28.08 [21.09, 35.11] | +9.90 [5.82, 13.76] | −0.00016 [−0.00075, 0.00048] |
| 0.50 | Colocated | Ordinary quadratic | 12 | +17.27 [13.93, 20.66] | +1.13 [−0.56, 3.04] | +0.00011 [−0.00061, 0.00094] |
| 0.50 | Split | Doubled SiLU | 12 | −3.78 [−6.90, −1.69] | −3.26 [−5.64, −1.52] | −0.00020 [−0.00197, 0.00121] |
| 0.50 | Split | Ordinary quadratic | 12 | −0.78 [−1.30, −0.39] | −0.48 [−1.13, 0.09] | −0.00001 [−0.00080, 0.00069] |
| 0.25 | Colocated | Doubled SiLU | 12 | +10.50 [6.29, 15.32] | +0.13 [−1.78, 2.47] | +0.00005 [−0.00142, 0.00169] |
| 0.25 | Colocated | Ordinary quadratic | 12 | +6.12 [3.73, 8.90] | −4.17 [−5.73, −2.69] | +0.00179 [0.00019, 0.00370] |
| 0.25 | Split | Doubled SiLU | 12 | −0.56 [−1.00, −0.13] | −0.39 [−0.78, −0.04] | +0.00209 [0.00002, 0.00422] |
| 0.25 | Split | Ordinary quadratic | 12 | −0.26 [−0.56, 0.00] | −0.04 [−0.35, 0.30] | +0.00053 [−0.00084, 0.00183] |
| 0.125 | Colocated | Doubled SiLU | 12 | +4.08 [2.39, 5.82] | −1.52 [−2.26, −0.82] | +0.00266 [0.00076, 0.00475] |
| 0.125 | Colocated | Ordinary quadratic | 12 | +0.26 [−0.35, 0.82] | −3.82 [−5.12, −2.52] | +0.00356 [0.00194, 0.00535] |
| 0.125 | Split | Doubled SiLU | 12 | −0.13 [−0.30, 0.04] | −0.04 [−0.22, 0.13] | +0.00327 [0.00143, 0.00528] |
| 0.125 | Split | Ordinary quadratic | 12 | +0.26 [0.04, 0.52] | +0.17 [−0.04, 0.43] | +0.00128 [0.00004, 0.00265] |
| 0.0625 | Colocated | Doubled SiLU | 6 | +0.35 [0.00, 0.87] | −0.87 [−1.39, −0.26] | +0.00022 [−0.00124, 0.00225] |
| 0.0625 | Colocated | Ordinary quadratic | 12 | −0.04 [−0.52, 0.39] | −1.35 [−2.04, −0.69] | +0.00233 [0.00102, 0.00374] |
| 0.0625 | Split | Doubled SiLU | 12 | −0.09 [−0.22, 0.00] | −0.09 [−0.22, 0.00] | +0.00331 [0.00208, 0.00471] |
| 0.0625 | Split | Ordinary quadratic | 12 | 0.00 [0.00, 0.00] | −0.09 [−0.22, 0.00] | +0.00144 [0.00056, 0.00246] |

At 0.50, colocated doubled SiLU and ordinary quadratic reached their first recorded right endpoints at median updates 32 and 48. Their controls reached theirs at 48 and 64. At 0.25, these medians were 64 versus 96 for SiLU and 96 versus 96 for quadratic. The quadratic equality reflects coarse recording ages, so the equal-update comparison and the fitted interpolation use different states even when the two median right endpoint ages agree. Near the bottom of the table, split-arm strict accuracies range from 99.0% to 99.9%, which limits the differences this measure can detect.

Under the doubled nuisance scale, each of the 16 matched choices of fit target, placement and contrast had higher held NLL with the larger even term. All 16 pointwise lower bounds were above zero. At 0.25, the colocated differences were +0.02643 [0.02019, 0.03360] for doubled SiLU and +0.01734 [0.01114, 0.02314] for ordinary quadratic. Strict accuracy on that panel changed by −3.30 and −3.82 points, respectively. This nuisance diagnostic retains the held composition cells and uses new draws at double the coordinate standard deviation. [Both arms and both held panels for every target](matched-fit-loss.safe.json)

The shrinking gains are consistent with faster progress on the original fit objective explaining much of the fixed-update advantage. Early colocated SiLU still classified more complete quartets at the same loss. Its split counterpart classified fewer. The matched contrasts also show higher held loss under stronger nuisance for the larger term. The reanalysis used the original generated task and already reported held family. Its intervals are exploratory and pointwise across settings. Conditional matching on a single scalar and the use of interpolated states limit causal claims about the optimizer trajectory or any extrapolation to natural evidence.

## Replay and controls

For each arm, seed and placement, the runner finds the first stored adjacent checkpoint pair whose fit loss encloses the target. It authenticates all 1,344 checkpoint files through the original fit/development lock and checks the recomputed losses at used endpoints. If the first crossing ends at update $t$, the same-update comparison uses the control arm's $t$ for both arms. This is a point comparison on the same paired roster. The registered fixed-update study instead averages accuracy across log-update ages.

For the matched comparison, the diagnostic builds the full parameter state
$\theta(\alpha)=(1-\alpha)\theta_{\rm before}+\alpha\theta_{\rm after}$.
It bisects $\alpha$ on the measured fit loss of that state. A crossing can occur between recorded checkpoints, and the interpolated state can lie off the optimizer trajectory. The run wrote the fit-only file before constructing either held panel. It contains bracket membership, endpoint hashes, mix coefficients, realized fit loss, reconstructed parameter hashes and the fixed paired scoring roster. Across 378 state/target matches the largest absolute NLL error was $9.996\times10^{-12}$, within the required $2\times10^{-9}$. At fit NLL 0.0625, six ordinary colocated SiLU fits did not cross by update 256. That row conditions on the remaining six pairs. All other rows use twelve.

The generated control admits an analytic solution $\alpha=0.163531481061$ for a one-row head targeting NLL 0.25. The parameter solver found $\alpha=0.163531481056$, yielding NLL 0.250000000009. Choosing a coefficient by interpolating the endpoint NLLs as numbers would have yielded actual model NLL 0.007243116612. A second fixture trace crosses the same threshold twice and checks that the first recorded bracket wins and that an unreachable target stays censored.

Paired effects subtract the two arm results per seed and resample those differences 20,000 times with replacement. Arm means, seed differences and all intervals are in the held receipt. Two independent checkpoint archives produced byte-identical diagnostic locks and held receipts with Python 3.11, Torch 2.10.0 and NumPy 2.4.6. [Fit-only lock](matched-fit-loss.lock.json) · [Scoring code](match_gain_fit_loss.py)

```sh
python3.11 -B match_gain_fit_loss.py --checkpoints "$ORIGINAL_96_FIT_CHECKPOINTS" \
  --output-dir "$FRESH_DIAGNOSTIC_DIRECTORY"
python3.11 -B plot_matched_fit_loss.py
```
