# When does the right token move up?

![Ranking and confidence through seven checkpoints](trajectory.png)

## Why rankings matter

Imagine that the correct next word ranks tenth. Its probability is at most one tenth because nine alternatives each receive at least as much. This gives a floor of log 10 nats under its loss. Multiplying every score by the same positive number changes confidence while leaving that floor fixed. During training the floor itself can move.

For probability p and one-based rank r, the exact loss is **log r + log(1/(rp))**. The second term is nonnegative. It measures the room above the floor, including how probability is distributed over alternatives. It need not be removable by temperature scaling. We average both terms over the same tokens. The exponential of average log rank gives geometric mean rank. [Eleven checked Lean statements and assumptions](proof/README.md) · [Interactive example](https://www.raulv.dev/KAM/rank.html)

## The intervention

We trained a two-block decoder with a 2,046-token vocabulary. Dot attention uses scaled query–key inner products. The radial variant subtracts half the squared key norm before scaling. This is equivalent to scoring by negative half squared distance because the missing query term is constant across keys. The two rules use identical parameter shapes.

Ordinary training (L) learns from the observed token. For the first 1,024 updates, the teacher condition (C) assigns 90% weight to that token and 10% to a smoothed distribution of successors to the previous token. Counts exclude the training example's fold. Both arms then train on ordinary targets alone through update 2,048. Each run sees 9,830,400 target presentations over two passes. Both decoders use nine matched initializations, identical data order and the same optimizer schedule. The comparison matches token budgets. Constructing and applying the teacher costs extra.

At each checkpoint we fit one positive inverse temperature per model on development data. The initial solutions all hit the lower bound of 0.5. We checked rank before and after scaling at every position with ties going to the smaller token ID. The temperature adjustment and the movement of the rank floor can therefore be measured separately.

## Five previously examined sources

Each checkpoint covers 256 windows of 150 targets in each of Reuters, reviews, XSum, arXiv and C4. The largest measured teacher advantage came early. At update 128, calibrated loss fell by 49.99 millinats for dot and 52.63 for radial. Log rank accounted for 44.21 and 47.27 of these amounts. The advantage narrowed before teacher removal and narrowed further during ordinary training. The timing is descriptive. Demonstrating an effect of removal requires an arm that continues the teacher.

| Final contrast | Calibrated loss difference | Log rank difference | Favorable starts, loss / rank |
|---|---:|---:|---:|
| Teacher minus ordinary, dot | −16.94 [−19.75, −14.15] | −11.43 [−13.82, −9.09] | 9 / 9 |
| Teacher minus ordinary, radial | −20.80 [−25.44, −15.72] | −14.39 [−18.52, −10.21] | 9 / 9 |
| Radial minus dot, ordinary | −11.84 [−25.77, 0.30] | −7.96 [−18.39, 1.00] | 7 / 5 |
| Radial minus dot, teacher | −15.70 [−26.48, −7.23] | −10.91 [−16.92, −5.71] | 9 / 9 |

Differences in millinats per target. Each start count is out of nine. Intervals use 180,000 paired bootstrap draws over starts and 32-window blocks within each fixed source, adjusted for the 16 planned comparisons at steps 1,024 and 2,048. The teacher improved final top-one accuracy by only 0.042 percentage points for dot and 0.043 for radial. A change in the ordering below first place can be invisible to accuracy.

A win with the teacher and an uncertain result without it do not establish that the teacher especially benefits radial attention. A separate exploratory difference of differences for calibrated loss was −3.86 [−8.53, 1.39] millinats at step 2,048. The log-rank interaction was −2.95 [−7.43, 1.83]. Both intervals include zero after adjustment over four exploratory comparisons.

[Diagnostic plan](PLAN.md) · [Trajectory](trajectory.csv) · [Per-source scores](sources.csv) · [Paired tests](tests.csv) · [Exploratory interactions](interaction.csv)

## Transfer to 616 meetings

![Teacher and attention effects at the final checkpoint](transfer.png)

We froze the replication before scoring. The panel uses one 151-token window per meeting in Denver (365), King County (112) and Alameda (139). Each government receives equal weight. Together these windows give 92,400 scored positions per fit. Two records with ambiguous dates and one short record were excluded. None of the 73,920 length-32 sequences matched the archived reference set. The broader project used other MeetingBank governments before. These three are a single spoken-language domain.

| Decoder | Training | Raw NLL | Calibrated NLL | Calibrated perplexity | Top-one | Mean log rank |
|---|---|---:|---:|---:|---:|---:|
| Dot | Ordinary | 5.1957 | 5.1727 | 176.39 | 10.299% | 3.3091 |
| Dot | Count teacher | 5.1646 | 5.1456 | 171.67 | 10.375% | 3.2884 |
| Radial | Ordinary | 5.1711 | 5.1486 | 172.18 | 10.442% | 3.2931 |
| Radial | Count teacher | 5.1349 | 5.1171 | 166.85 | 10.484% | 3.2695 |

Perplexity is the exponential of the equally weighted mean calibrated NLL. Top-one accuracy was secondary. Temperature was fitted on separate development text, never on meetings.

| Final contrast | Calibrated loss difference | Log rank difference | Favorable starts, loss / rank |
|---|---:|---:|---:|
| Teacher minus ordinary, dot | −27.15 [−36.84, −16.37] | −20.69 [−28.24, −12.70] | 9 / 9 |
| Teacher minus ordinary, radial | −31.48 [−42.86, −17.96] | −23.54 [−32.78, −12.34] | 9 / 9 |
| Radial minus dot, ordinary | −24.15 [−44.37, −9.77] | −16.03 [−30.00, −6.19] | 9 / 9 |
| Radial minus dot, teacher | −28.48 [−43.89, −11.82] | −18.88 [−29.41, −6.99] | 9 / 8 |

Differences in millinats per target, adjusted over eight comparisons using 180,000 paired draws over starts and 104 shared calendar months. All eight met the registered criteria, including favorable signs in each government. No sign changed when dropping any one calendar year. Long-running local topics may still induce dependence across months. The intervals condition on these governments and the same nine fitted starts.

**Interpretation.** The count teacher improved both architectures. With that teacher, the radial advantage replicated on the new meetings. At the same teacher setting, 18.88 of the 28.48 millinats of improvement on meetings came from a lower log-rank floor. That is an accounting identity. It rules out explaining the whole gain by positive temperature rescaling. It leaves open whether the model learned local transitions, evidence retrieval or something else. The ordinary radial comparison passed on meetings alone. This study does not establish superiority across model sizes, objectives or domains.

[Replication plan](transfer/PLAN.md) · [Scores by government and checkpoint](transfer/trajectory.csv) · [Adjusted contrasts and year deletions](transfer/tests.csv)

## Audit scope

The two HPG evaluations used 14 L4 jobs and 2,421 GPU seconds combined. They replay the same 36 fits. We matched all 252 training-state fingerprints per evaluation to the original runs, all training rows and the development calibration settings across evaluations. Model code, scoring scripts, aggregate CSVs and proof are included. Scripts depend on the original token arrays and reference traces. This release does not redistribute raw training or meeting data.
