# What changes when the cutoff moves?

On 533 previously scored meetings, ordinary radial training saved 21.48 millinats per target over dot. The apparent 1.97 millinat penalty below the answer became a 4.33 millinat saving when we averaged over two fixed lists. Choosing either model’s list alone gave opposite conclusions. Total loss stayed the same under every accounting rule.

## Count the same tokens twice

Suppose the answer goes from second to first. Its former rival now counts as part of the tail. Even if that rival loses probability, the probability below the answer can rise. [Try it with four tokens](https://www.raulv.dev/KAM/cutoff.html).

For a list containing the answer, the outside cost is minus the log probability of the whole list. The within cost is minus the log of the answer’s share of that probability. These sum to the answer’s loss. We evaluate the list through the answer in dot order for **both** models, repeat in radial order and average. The lists share 72.9% of their union on average under ordinary training. We include ties by increasing token ID.

| List used under ordinary training | Within saving | Outside saving | Total saving |
|---|---:|---:|---:|
| Each model’s own list | 23.44 | −1.97 | 21.48 |
| Dot list for both | 50.03 | −28.55 | 21.48 |
| Radial list for both | −15.74 | 37.21 | 21.48 |
| Equal average of fixed comparisons | 17.15 | 4.33 | 21.48 |

All entries are dot minus radial, millinats per target, rounded independently. Moving the cutoff shifts 6.30 from the outside saving into the within saving. The within term includes changes in rank. The previous [ranking analysis](../teacher-removal/README.md) separated rank from competition.

![List dependence through training](split.png)

The reference choices diverge during training. At the last update, even a small shift toward the dot reference changes the conclusion about the outside cost. The zero crossing is about 56.6% weight on the dot list. Equal weighting is the unique constant blend that reverses the difference exactly when model names are exchanged for every pair of reference savings. The [Lean proof](proof/README.md) explains the symmetry and cancellation. A symmetric answer can still depend on which lists enter the average.

## How reliable is the split?

Ordinary training saved 17.15 [5.99, 30.79] within and 4.33 [1.26, 7.46] outside under equal weighting. These passed in nine and eight starts respectively, with both city means favorable. With count guidance the estimates were 21.54 [4.26, 37.01] and 4.29 [1.21, 7.79]. Each favored radial in only seven starts, missing the required eight. Neither training rule gave a sign that survived both reference choices. We cannot conclude that radial generally suppresses distracting words.

This diagnostic uses the same [MeetingBank](https://doi.org/10.5281/zenodo.7983743) meetings and calibration as the earlier comparison. All 36 trajectories matched training and dev receipts before score access, and the 16 prior metrics reproduced within 1e-11 for every meeting and checkpoint. Eight L4 jobs used 1,255 GPU seconds. The [protocol](PLAN.md) pairs nine starts and 104 calendar months, preserves equal city weights and uses 200,000 bootstrap draws with Bonferroni adjustment over four two-sided intervals at family level 95%. Months may remain dependent. These are two cities in one corpus.

[Scores](scores.csv) · [Start estimates](starts.csv) · [Tests](tests.csv) · [Analysis](stats.py) · [Numerical fixture](fixture.py) · [Resampling check](audit.log)
