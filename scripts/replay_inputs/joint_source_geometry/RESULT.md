# Joint pretraining with historical source context

At equal parameter count, byte exposure, optimizer steps and retrieval horizon, a source-context score improves next-byte loss over the query-context score on four opened text cohorts. The inference weights are sensitive to the source term, but removing or shuffling just that term has a much smaller effect than changing which model was trained. This is a matched pilot on previously opened data. A separate new-data replication is required.

## Likelihood at the fixed 1,024-step checkpoint

Each of three paired fits per arm sees 1,048,576 byte targets. Both contextual arms add one coefficient to the original affine cache. At initialization neither uses its new input to change probabilities. The difference is where the same tied embedding retrieves a sixteen-byte mean. Training then updates both the embedding and decoder jointly with the memory head.

| Opened text | Bytes / documents | Short dot byte perplexity | Affine cache | Equal-width query context | Historical source context | Source gain vs query, nats/byte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WikiText publisher test | 290,912 / 60 | 10.355 | 6.967 | 6.967 | **6.949** | +0.00257 [0.00216, 0.00294] |
| Second WikiText panel | 57,344 / 56 | 10.284 | 7.125 | 7.126 | **7.108** | +0.00261 [0.00207, 0.00313] |
| Gutenberg | 32,768 / 8 | 18.547 | 11.588 | 11.601 | **11.524** | +0.00668 [0.00596, 0.00746] |
| Federal Register | 32,768 / 8 | 18.108 | 6.285 | 6.295 | **6.259** | +0.00584 [0.00478, 0.00662] |

The paired document intervals hold the three tested seeds together. Gutenberg has two positive seeds out of three. The other panels have three. The source arm leads the affine head by 0.00239–0.00551 nats per byte across the four panels. All four cross the predeclared source-versus-query threshold. The previously measured equal-data count reference remains substantially ahead on the identical publisher-test tape at 1.52139 nats per byte versus 1.93863. Training exposure is matched. Recorded optimizer time per fit averages 8.83 seconds for source, 7.16 query, 4.75 affine and 3.61 short dot on Turin L4s, excluding data staging and checkpoint evaluation. [Earlier count benchmark](../native_distant_pretraining/RESULT.md)

## Where the gain might come from

Moving equal probability mass off correct distant values raises source-arm loss by 0.536–0.780 nats per qualified byte. Moving that dose between wrong values leaves the observed probability unchanged. Restoring the original vote reverses the effect within numerical tolerance. This establishes causal use of retrieved values in the full model. The source-term intervention is much smaller. Permuting the historical prefixes at fixed model weights costs +0.000149 [0.000018, 0.000288] nats per byte on Federal Register and has no resolved effect on the other three panels. Zeroing the same coefficient at evaluation slightly improves the source-trained model on three panels. The trained coefficient is negative in all six contextual fits. Its sign does not identify an individual learned feature or a mechanism on its own.

![Training curves, paired held likelihood, pooled source contexts and matched-emission nearest neighbors](../../../docs/demo/media/joint-source-geometry.png)

The projection uses seed 710831 and 448 target/rival pairs across 56 previously opened articles. The shaded bands are 95% within-query permutation intervals. The axes are fit using the final prefix vectors and are held fixed across age. At the final checkpoint the two axes show 41–44% of variance across seeds. There is no consistent full-dimensional separation of correct versus rival prefixes after conditioning on the emitted byte. Only one seed's final full-space agreement exceeds its pairwise permutation band. Lean checks that a common linear isometry leaves every stabilized cosine on a centered prefix invariant. [Geometry protocol](GEOMETRY.md) · [Lean proof and audit](SourceGeometry.lean)

## Crossing trained decoders and retrieval heads

The trained decoder and head were independently swapped within each seed. In this comparison the shared embedding belongs to the decoder. Using the source-trained decoder accounts for almost all of the improvement. The crossed-head mean lies near zero in WikiText and is much smaller than the crossed-decoder mean on the two external panels.

| Opened text | Source-trained decoder effect | Source-trained head effect | Source-trained local decoder, with no cache |
| --- | ---: | ---: | ---: |
| WikiText publisher test | +0.00259 [0.00219, 0.00297] | −0.00003 | +0.01097 |
| Second WikiText | +0.00266 [0.00210, 0.00318] | −0.00005 | +0.01126 |
| Gutenberg | +0.00659 [0.00585, 0.00743] | +0.00008 | +0.01882 |
| Federal Register | +0.00550 [0.00451, 0.00626] | +0.00035 | +0.01594 |

Positive effects are nats saved per byte. Decoder and head main effects add to the diagonal result. The interaction is numerically small on all four panels. The local-decoder comparison evaluates the log probability from the same trained models before the cache read. The crossed cells can be off the training manifold. These paired results localize the gain to decoder-side parameters at the tested scale and leave the finer embedding-versus-layer attribution open. The first crossover launch completed the tensor work and failed to serialize arrays. The retry converted arrays to lists with identical numerical computation. Its CPU aggregate replay matches byte for byte. [Crossover protocol](CROSSOVER.md) · [Full estimates](cross-result.json) · [Receipts](cross-receipts.txt)

## Does pooling erase useful information?

An independent count experiment conditions on either the ordered four-byte history or the same four-byte multiset. Both use identical training target exposure and a shared unigram fallback. Strengths come from the original validation articles. The ordered version saves 0.5072, 0.5326 and 0.5161 nats per byte on the second WikiText, Gutenberg and Federal Register cohorts. Gains remain 0.5145–0.5596 nats per byte when both exact keys were observed. At 16 bytes, fewer than 5% of targets have an exact ordered key in training. This separates the existence of order information from sparse exact lookup coverage. The check reverses history while holding all symbols and the next byte fixed. The sorted predictor is exactly invariant. The ordered reversal comparison at 16 bytes has no targets with both orientations seen and supplies no equal-coverage estimate at that width. [Order protocol and results](order_audit/PROTOCOL.md) · [Exact order-swap result in Lean](PrefixOrder.lean)

![Ordered versus sorted history by prefix width and exact key coverage](../../../docs/demo/media/natural-order-audit.png)

In the matched synthetic order fixture the mean is at chance on paired histories with the same values, while a two-step recurrent contrast attains 100% on a held magnitude range. This only checks the representational distinction. It does not show that recurrent training will exploit natural order or improve pretraining. [Fixture receipt](order-fixture.txt)

## Reproduction

The numerical source fixture checks initial equality, strict causal windows, unchanged near votes, equal distant dose and source-coefficient gradients. Reuse the pinned native pretraining code and tape from the [original experiment](../native_distant_pretraining/REPRODUCTION.md), with its Python and PyTorch version. Run the training launcher with the original root on PYTHONPATH, then seal every training arm before executing the GPU and source geometry tests. The frozen seal binds the two independent previously used text tapes and the original WikiText test. Summarize the grouped outputs on CPU. The first seal launch reversed directory and mode arguments and exited before opening any test output. The corrected submission used exactly the same trained artifacts. The paired likelihood aggregate replays byte for byte. [Protocol](PROTOCOL.md) · [Sealed checkpoint receipts](run/QUALIFIED.json) · [Full likelihood results](result.json) · [CPU replay](CPU-REPLAY.txt) · [Slurm receipts](hpg-receipts.txt)
