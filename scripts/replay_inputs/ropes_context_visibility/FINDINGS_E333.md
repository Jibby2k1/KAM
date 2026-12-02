# ROPES field visibility

**The primary test missed its registered gate.** The KAM–dot word-F1 gap changed by +0.50 percentage points from both hidden to both visible, with a crossed paired 95% interval of [−8.75, +7.38]. The three seed effects were +2.83, +4.45, −5.77 points. The gate required a positive interval lower bound and positive effects in all three seeds.

The test reused all 1,688 official development questions with the same frozen Llama readers and fixed prompt layout. Every reader could see the question. Masks hid only the named source fields while preserving physical token positions. The full-context runs exactly reproduced the 11,816 archived full response records, including text, stop reason and generated-token count, before grading. The author scorer and the independent scorer agreed.

## Development scores

Each cell shows exact match / word F1 as percentages. The fitted reader columns average three matched checkpoint seeds. The untouched column represents one fixed checkpoint.

| Field visibility | Untouched Llama | Dot | KAM |
| --- | ---: | ---: | ---: |
| Both visible | 34.95 / 49.22 | 46.54 / 59.19 | 54.78 / 66.45 |
| Background hidden | 36.20 / 49.73 | 46.05 / 56.42 | 56.99 / 65.58 |
| Situation hidden | 11.91 / 21.16 | 18.52 / 27.40 | 17.61 / 26.76 |
| Both hidden | 31.99 / 43.97 | 31.77 / 42.03 | 39.02 / 48.80 |

## Paired estimates

The crossed paired 95% intervals use 8,192 draws over the three matched checkpoint pairs and 51 source components of the full development set. Each resampled component contributes all its rows. The seed distribution is estimated from three paired fits.

| Field visibility | KAM − dot exact match, pp | KAM − dot word F1, pp |
| --- | ---: | ---: |
| Both visible | +8.23 [+0.04, +16.30] | +7.27 [+0.28, +13.78] |
| Background hidden | +10.94 [−0.05, +23.90] | +9.16 [−0.45, +19.55] |
| Situation hidden | −0.91 [−5.09, +3.14] | −0.63 [−4.43, +3.10] |
| Both hidden | +7.25 [+1.61, +12.94] | +6.77 [+1.84, +11.94] |

Each row below subtracts the masked-mode KAM–dot gap from the full-mode gap.

| Masked mode | Change in exact-match gap, pp | Change in word-F1 gap, pp |
| --- | ---: | ---: |
| Both hidden | +0.99 [−9.62, +8.36] | +0.50 [−8.75, +7.38] |
| Situation hidden | +9.14 [+2.08, +16.60] | +7.90 [+2.06, +13.90] |
| Background hidden | −2.71 [−11.45, +4.72] | −1.89 [−9.66, +5.32] |

Hiding the situation reduced word F1 by 39.69 points for KAM, 31.79 for dot and 28.06 for untouched Llama. The corresponding secondary KAM–dot interaction was positive in all three paired seeds. The background-only view scored below the question-only view for all three reader families.

## Source sensitivity and timing

The prespecified exact-source-clean sensitivity includes 447 questions in seven components. The primary F1 contrast there is +3.95 [+0.26, +4.70] points. Brackets here give the minimum and maximum after leaving one component out. This is a descriptive sensitivity on the reused benchmark. Exact-source checks have limited coverage of undocumented overlaps and pretraining history.

5 readers used their complete E324 runs. Two KAM readers used 4 two-mode jobs under the frozen timing recovery rule. Original four-mode job scopes took 329.6–428.4 s. The separate two-mode scopes took 161.9–237.6 s. Each elapsed scope includes its own setup and amount of decode work. Mode-dependent output lengths and termination make these operational figures unsuitable for estimating an architectural speedup.

This is a fixed-input intervention on a previously evaluated development population. The resulting answer scores measure sensitivity to input visibility under the original prompting, masking and generation rules. The experiment leaves answer copying, format changes and other reasons for the score differences unresolved. The author test stays closed.

## Reproduce

Approved aggregate SHA-256 `6511fc52614d62e3b704d839ca20791b913a460238512edf6fa0d99e6b058cd4`.
Run `python3 reproduce_e333.py --aggregate PATH --output DIRECTORY` to verify the public-safe aggregate and regenerate this note. Add `--plot` with Matplotlib installed to regenerate the figure. Interval endpoints are transcribed from the sealed aggregate. The independent arithmetic verifies all pooled scores, seed means and paired point differences.
