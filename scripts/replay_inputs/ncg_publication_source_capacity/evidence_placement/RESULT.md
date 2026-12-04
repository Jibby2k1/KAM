# Exact evidence placement on the NCG training release

The documented “from sentence” interpretation locates **26 exact evidence placements on 20 distinct papers**. The exact placement lane supplies at most **six three-paper families** before relation, role, rights and overlap checks. Even if all **43** coordinate-valid papers with a legacy-parsed primary graph supplied distinct eligible witnesses, combining those papers with the 20 new-placement papers would give at most **21 three-paper families**. The planned capacity threshold was 24. We closed these two lanes without opening paper text, making examples or assigning any model role. These are upper bounds on the two specified lanes. A separate study would be needed to evaluate other evidence conventions in the add-on’s parse-only files. [Placement protocol](PROSPECT_AND_RUN.md) · [Original source registration](../PROSPECT.md)

Of 237 papers, 209 passed the original coordinate checks and 133 of those had an ExperimentalSetup or Hyperparameters graph. Their primary graphs split into 43 legacy passes, 69 stops at dictionary objects, and 21 malformed JSON records. Of the 69 dictionary stops, 58 had the documented structure and exactly agreeing graph/flat label sets. The add-on examined their 108 evidence fields.

| Outcome | Fields |
| --- | ---: |
| Exact source line and phrase placement | 26 |
| Competing paths fit the quoted source line | 78 |
| Phrase annotation did not resolve uniquely | 3 |
| No path had the complete literal footprint | 1 |

Agreement between graph and flat labels proved much easier than locating a unique passage that supplied those labels. A more permissive match would require its own validation before it could support a causal intervention. Exact, unique target graph paths in the complete graph, source disjointness and permitted paper-level text use would still require separate checks if this source were reopened.

HPG CPU job **54243871** completed and reproduced the original syntax and grammar aggregates exactly. The aggregate-only output was independently authenticated as **52afdb61c17f8ef45b244417c56fe399aa2f099d197d1e46892bf8c6370da254**. It contains no source text, examples or model scores. No annotation was repaired. [Verified aggregate](placement-54243871.safe.json)
