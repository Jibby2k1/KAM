# What should a neural model learn beside a count table?

On the same 1,024 RFC abstracts, two interventions separate the information in the table from the way training weights examples. Lower perplexity means better predictions.

| Training | Dot alone | Radial alone | Dot with counts | Radial with counts |
|---|---:|---:|---:|---:|
| Ordinary | 156.54 | 156.54 | 123.89 | 123.56 |
| Confidence weighting with a uniform reference | 219.73 | 219.17 | 134.85 | 134.27 |
| Half ordinary and half blend loss with counts | 160.24 | 160.03 | 122.52 | 122.17 |

Each deployment uses the same evaluation protocol. The uniform reference changes training only. The two interventions have different reference distributions and different losses. Compare each with its paired ordinary control.

- [Uniform reference](uniform/RESULTS.md) shows that even an uninformative table can lead training to neglect low-probability targets.
- [Anchored training](anchor/RESULTS.md) keeps at least half of the ordinary gradient on every target. The blend improved in all 24 fits per scorer. The standalone model lost in all 24.
- [Formal analysis](anchor/proof/README.md) states the assumptions for the population optimum. Calibration and finite training can move the deployed model outside those assumptions.

These are mechanism studies on previously examined data. Both architectures exhibit the tradeoff. The comparisons do not establish an advantage specific to radial attention.
