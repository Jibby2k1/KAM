# Does a burst of larger steps improve prediction?

A schedule based on Adam’s decay rate improved loss and rank on new books and research abstracts, and on previously examined project descriptions. On software manuals, rank improved but the loss comparison remained unresolved. Both scoring rules beat the reverse schedule on all four panels. **A constant increase remains a strong alternative.** None of the external comparisons established an advantage over it.

![Three paired comparisons with separate horizontal scales](transfer.png)

## Start from ordinary training

Each 1,712,004-parameter decoder has two local attention blocks of width 192 with three heads each. Attention sees at most three positions per layer. The vocabulary has 2,046 pieces. The two models share the same residual clamp, training windows, masks, data order and initialization within each pair. Dot scores use q·k/8 and radial scores use (q·k − ‖k‖²/2)/8. This comparison addresses this specific score change.

An ordinary pass has 128 updates of 32 windows with 150 targets per window. It uses 1,024 ACL abstracts, 1,536 Reuters articles and 1,536 BillSum windows. Fork separately from the ordinary path at steps 33, 65 and 97. For the next 31 steps multiply the adaptive part of each update by a predetermined scalar. Leave Adam’s stored moments and the separate weight decay rule intact. The model then follows its own gradients.

* **O** keeps the multiplier at one.
* **G** starts between 2.72 and 2.94 and decays toward one using the [second-moment approximation](../adam-schedule/).
* **R** reverses those 31 multipliers.
* **C** holds the multiplier at their root mean square.

The last three share the same sum of squared multipliers. The resulting parameter movement need not match. Because we score immediately after the last update, a cost from taking the largest steps last could explain part of the timing difference. Persistence beyond this endpoint remains open.

## External test

The two external sources were selected and the comparisons fixed before inspecting these outcomes. We used one 151-piece window per work, predicting positions 2 through 151. Prior records were screened for overlap. The same six starts crossed with four orders and three intervention times were used on all four panels. The two studies have identical non-evaluation trajectories. They do not constitute independent training replications.

|Source and scorer|Perplexity O → G|Top-one O → G|Loss saved vs O|vs C|vs R|
|---|---:|---:|---:|---:|---:|
|Books dot|986.18 → 973.93|2.81% → 3.04%|12.50 [6.29, 19.81]|2.97|23.03|
|Books radial|985.05 → 975.73|2.83% → 3.04%|9.51 [3.69, 16.37]|3.37|23.49|
|Abstracts dot|395.06 → 367.94|7.85% → 8.43%|71.13 [60.28, 89.01]|−3.76|26.45|
|Abstracts radial|393.47 → 366.85|7.89% → 8.45%|70.07 [59.76, 87.55]|−2.85|26.95|

Savings are millinats per next piece. The two studies separately adjusted for 54 comparisons using 100,000 paired resamples over starts, orders and works or source clusters. The external study used 256 surname groups and 16 journal-month clusters. The earlier study used 256 manuals and 133 project calls. The small number of orders and possible dependence across months limit inference. Treat these as conditional results for these models and rosters.

* The 256 [Project Gutenberg](https://www.gutenberg.org/) books represent distinct surnames. All 232 previously represented surnames were fiction-labelled and just two of 24 new surnames were. Differences between these groups cannot isolate author familiarity.
* The 256 [Europe PMC](https://europepmc.org/) abstracts came from six journals in January through March 2025. Dropping any journal left savings of 64.74–75.64 millinats for dot and 63.79–74.49 for radial. Equal weighting by journal yielded 73.71 and 72.84. Six journals provide limited evidence about other publishers.

## Did radial benefit more?

![Paired interactions by source](interaction.png)

We calculated dot loss minus radial loss at each schedule and compared those differences between schedules. For example, on books G saved 9.51 millinats for radial and 12.50 for dot. The interaction was −2.99. The same contrast favored dot descriptively on every panel, while log rank favored radial. **All 84 adjusted intervals in the exploratory architecture comparison included zero.** These contrasts share fitted models. Agreement in sign across panels cannot be counted as four independent replications. Equivalence remains unproven.

The HPG starting hashes agreed within training pairs. Local CPU initialization reproduced the pairing but did not reproduce the HPG hashes. The 48 paired GPU jobs across both experiments used 2,052 L4 seconds. The analysis verified trajectory fingerprints, ordinary replays, identity controls and all 5,184 sensitivity summaries.

[External scores](external-scores.csv) · [External comparisons](external-tests.csv) · [Earlier scores](online-scores.csv) · [Earlier comparisons](online-tests.csv) · [Architecture effects](architecture.csv) · [Figure code](figure.py)
