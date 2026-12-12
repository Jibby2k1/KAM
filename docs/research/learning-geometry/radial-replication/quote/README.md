# How much can one punctuation token change perplexity?

[Automatic calibration on new sources](../tilt/README.md)

**Changing 0.119% of training labels recovered more than half the original loss gap on two code collections for both attention rules.** A fixed output adjustment achieved slightly better mean code scores without retraining. The joint test failed because a backtick control also improved NumPy. These are next-token predictions on selected openings. No programming tasks were solved.

![Eight collections and three ways to change token exposure](quote.png)

## What improved?

On Python, training with more double quotes reduced radial perplexity from 1114.69 to 986.22. On NumPy it fell from 1214.98 to 1097.56. A constant change to two output logits gave 981.99 and 1079.86. Dot showed the same pattern. On XSum the ordering reversed, with quote training ahead of the output correction.

For radial on Python the directly affected double-quote targets saved 147.39 millinats per overall target. All other tokens together cost 24.94, leaving 122.45 saved. NumPy saved 139.48 on that token and spent 37.84 elsewhere. This is evidence for a narrow effect of token exposure. A context-free predictor in the [earlier comparison](../source-cost/README.md) still achieved lower NumPy perplexity with training sample A.

## The control mattered

The control replaced the same single quotes with backticks. It improved NumPy by 77.63 millinats for radial. A post hoc decomposition assigned 81.55 to the backtick token itself and −3.91 to all others. There were 57 backtick targets in seven of 18 NumPy groups, compared with 12 in four of 89 Python groups. The effect was uneven across packages. We retained the control and the failed test.

| Panel and model | Gain vs original | Lower limits, group / start | Gain vs control | Lower limits, group / start | Positive starts vs control |
|---|---:|---:|---:|---:|---:|
| Python dot | 116.44 | 86.77 / 96.79 | 122.27 | 92.32 / 106.56 | 9/9 |
| Python radial | 122.45 | 93.25 / 102.24 | 127.61 | 98.40 / 110.14 | 9/9 |
| NumPy dot | 87.66 | 46.40 / 66.68 | 16.47 | −92.90 / 0.17 | 7/9 |
| NumPy radial | 101.64 | 51.81 / 83.82 | 24.01 | −88.54 / 7.07 | 8/9 |

Gains are millinats per total target. All nine starts improved versus original for all four pairs. Mean gains exceeded half the earlier sample difference, with positive bounds against zero. The intervals do not establish that the population gain exceeds half. Neither NumPy control comparison passed the group uncertainty test. No secondary panel regressed by more than five millinats under quote training.

## Perplexity across eight opened collections

Lower is better. Quote and control change training. Bias changes only the original network’s output.

| Panel | Dot original | Dot quote | Dot control | Dot bias | Radial original | Radial quote | Radial control | Radial bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python | 1133.42 | 1008.84 | 1140.05 | 998.04 | 1114.69 | 986.22 | 1120.45 | 981.99 |
| NumPy | 1241.68 | 1137.47 | 1156.36 | 1103.50 | 1214.98 | 1097.56 | 1124.23 | 1079.86 |
| XSum | 191.63 | 182.84 | 191.97 | 185.30 | 190.59 | 181.99 | 190.91 | 184.30 |
| BillSum | 292.20 | 292.79 | 264.90 | 292.69 | 306.29 | 305.31 | 281.76 | 306.83 |
| arXiv | 187.97 | 188.17 | 186.47 | 188.09 | 186.89 | 186.47 | 184.80 | 187.02 |
| C4 | 273.24 | 271.84 | 273.47 | 271.93 | 270.99 | 269.62 | 271.21 | 269.71 |
| News | 96.21 | 96.60 | 96.61 | 96.37 | 95.75 | 96.16 | 96.16 | 95.91 |
| PubMed | 64.05 | 64.05 | 64.05 | 64.07 | 63.19 | 63.23 | 63.20 | 63.21 |

## Training and evaluation

Each network used 1.71M parameters, 1,024 updates, and 4,915,200 next-token labels. Half the prefixes came from news B and half from PubMed A. We fixed the evaluation data, all 151 token positions, initialization, data order and the remaining training tokens. In 3,659 news openings we changed 5,835 standalone single quote tokens, 0.119% of training labels. Their new identities affect both next-token targets and later inputs. We used one fixed random mask for both treatment and control across nine starts and two orders. These synthetic replacements can alter grammar. They do not represent a new tokenizer.

The output-only alternative adds the change in log frequency between the original and edited training labels, using add-half smoothing, then normalizes over vocabulary. The double quote receives +4.347 and the single quote −0.673. This is a fixed shift for every prediction. It assumes the corresponding frequency change is appropriate across contexts.

The eight panels were previously opened. These are next-token scores, with 35,100 Python targets and 7,200 NumPy targets, including 1,092 and 212 standalone double quotes respectively. Resampling uses 89 and 18 package or file groups, then separately nine paired starts. The [decision rule](PLAN.md) uses one-sided bounds across sixteen tests. The intervention was motivated by the prior [token decomposition](../source-cost/README.md).

## A safeguard for a frequency correction

As a secondary calculation we combined the original and bias-adjusted distributions with equal initial probability, updating the weights from observed labels. The [derivation](MIX.md) gives a worst-case loss of log(2) extra nats per document relative to the better fixed predictor. Over 150 targets, that is at most 4.621 millinats per target. For radial, the implied mixture saved 124.93 on Python and 115.95 on NumPy. The largest mean regression across the other six panels was 0.48. We reconstructed exact sequence scores from the two document losses, verified the algebra with 512 independent synthetic sequences, and checked the bound on all 581,040 document and fit combinations. This calculation says nothing about runtime.

## Reproduction

All 216 original checkpoint hashes, 36 training trajectories and baseline document scores matched. The two retrained arms added 72 fits. The 27 HPG tasks used 1,719 L4 seconds. Independent calculations from document records reproduced all eight primary estimates and sixteen lower bounds.

Use NumPy to run `python analyze.py` and `python output.py`. Run `python chart.py` with Matplotlib. The panel archives index original, double-quote, backtick and output-only arms, then start, order, attention type and total or standalone quote contribution. Group totals support paired resampling. [Training](scale.py), [mask generation](generate.py), [extraction](extract.py), [independent audit](verify.py) and [mixture calculation](mix.py) document the original run and require private inputs or results.
