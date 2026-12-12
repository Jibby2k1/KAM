# More repetition reduced the cost of a wider active vocabulary

[Protocol](PROTOCOL.md) · [Why the earlier control failed](../factors/REPORT.md) · [Natural prefix test](../supervision/REPORT.md)

![Performance when active symbol sets and training exposure change.](effects.svg)

Both controls completed all 64 test quartets in each of six paired seeds at step 256. The gate passed. Each score is the fraction of synthetic quartets with all four signs correct, averaged over seeds. No ordinary language accuracy was measured.

| Query | Passes per tuple | 4 symbols | 32 symbols | Wide minus narrow, points (95% interval) |
|---|---:|---:|---:|---:|
| Dot | 2 | 97.66% | 77.73% | −19.92 [−24.90, −14.10] |
| Dot | 16 | 100% | 94.86% | −5.14 [−9.47, −0.91] |
| Restored SiLU | 2 | 100% | 91.86% | −8.14 [−15.92, −1.92] |
| Restored SiLU | 16 | 100% | 99.77% | −0.23 [−0.62, 0.00] |

The vocabulary gap shrank by 14.78 points for dot [9.15, 20.77] and 7.91 for SiLU [1.76, 15.56]. Both changes passed the registered direction rule. On the wider vocabulary, repetition improved dot by 17.12 points and SiLU by 7.91. Neither narrow repetition effect passed. The remaining high-exposure dot penalty narrowly passed the five-point cutoff. The SiLU difference remained unresolved. No between-query test was registered.

The common first tuple alone showed a low-exposure change of −48.44 points for dot and −0.26 for SiLU. At high exposure these were −0.26 and zero. The average penalty varies by symbol identity. Training completion for the wider vocabulary tracked test completion closely, rising from 77.98% to 95.67% for dot and 91.73% to 99.92% for SiLU.

Every tuple saw the same 128 filler contexts twice or 16 times, giving 256 or 2,048 training quartets per tuple. Each trained tuple used the same 64 held-out fillers as the earlier pilot. These are disjoint from training, though previously evaluated. The count of 4 or 32 refers to active cue and value symbols. The output vocabulary stays at 2,046. Width increased from one to eight disjoint four-symbol sets. Fixed positions, known symbols, pair-only loss, shared markers and constant output vocabulary limit generalization. Matching exposure at 256 updates changes batch size and total compute. A tuple also contributes less weight to the mean gradient in wider batches. The results identify the effect of this training design, without isolating vocabulary size from those optimizer effects.

[Figure](effects.svg) · [Paired estimates](effects.csv) · [Scores](scores.csv). Arm digits give tuple count then contexts per tuple per update. D is the signed quartet interaction and E subtracts the nearby sham interaction. Intervals are nominal paired percentiles from 4,000 crossed draws of seeds and filler indices. Direction flags require an interval excluding zero, at least five agreeing seeds and at least five points in magnitude. Shared-tuple checks are descriptive.

## How to read the difference between queries

The registered comparisons vary width and repetition within each query. As an exploratory comparison, SiLU minus dot was +2.34 percentage points at four symbols and low exposure, zero at four symbols and high exposure, +14.13 at 32 symbols and low exposure, and +4.92 at 32 symbols and high exposure. In each wide condition five paired seeds favored SiLU and one tied. The experiment tests held-out fillers around familiar symbols. It cannot establish that the model learned a rule for arbitrary symbols.
