# Which heads will matter at the end of training?

See the [illustrated analysis](xpieceorderplane-v1/RESULTS.md) first. Both models looked back about as far on average. They differed in how consistently they divided the work across heads when trained in different orders.

1. [Original timing test](xpieceheadtime-v1/RESULTS.md) measures when the most distant-looking head becomes predictive of the final suppression gap. The joint test at 32 updates failed.
2. [Transfer](xpieceheadtransfer-v1/RESULTS.md) tests the interventions on new documents with the same trained models. The suppression result and the effect of matching displacement size transferred.
3. [Geometry](xpieceorderplane-v1/proof/README.md) explains what survives when the average over heads and the shared pattern across orders are removed. The link to prediction cost is exploratory.

The tables support checks of aggregate calculations. Individual source texts, trained states and document-level bootstrap inputs are excluded. Inspect individual paths with the [head explorer](https://www.raulv.dev/KAM/head-tracks.html).
