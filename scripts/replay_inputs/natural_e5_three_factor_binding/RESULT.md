# English cue geometry separates the instruction more strongly than the answer

Frozen E5 forms a consistent direction when the final instruction changes from “requested role” to “other role.” Across **512 held HotpotQA article pairs**, the directions for that instruction have consistency **0.945** on a scale from zero to one. The three-way interaction accounts for **0.0095%** of the prompt variation within a family. All four learned heads solve **0 of 512 complete families** at every saved age across all eight paired fits. Each family requires the right candidate in all eight cue combinations. [Prospective comparison](PROTOCOL.md) · [Exact aggregate](held.safe.json.gz)

![Eight English prompt-state centroids, full factorial embedding variation, and retrieval acquisition curves](../../../docs/demo/media/english-cue-geometry.png)

[Vector figure](../../../docs/demo/media/english-cue-geometry.pdf)

## What the encoder represents

The eight prompt states cross the requested role, the mapping from roles to people in the note, and the final choice instruction. Opposite choice instructions separate the two clouds in the first panel. The blue and orange points within each cloud carry different correct answers. The plot keeps **62.69%** of within-family embedding variation on its two axes. The measured lengths in the second panel use the original 384 coordinates.

| Measured cue effect | Direction consistency | RMS embedding displacement |
| --- | ---: | ---: |
| Requested role | 0.507 | 0.02993 |
| Note assignment | 0.035 | 0.01492 |
| Final choice instruction | 0.945 | 0.03577 |
| Three-way interaction | 0.055 | 0.00048 |

Consistency is the norm of the average direction vector divided by the RMS norm of the individual vectors. The final rule creates a largely shared displacement across families. Changing the assignment varies in direction across families. The third-order coefficient measures how much the response to changing one factor depends jointly on the other two. Its dot product with the fixed article-key difference is the target-aligned score moment for the original encoder. For the 512-family role that moment is **−0.0000072** on average. A tiny but nonzero coefficient in the encoding and a usable candidate margin are separate observations. [Fixed-reader Lean identities](EnglishCube.lean) · [Graph and cue measurements](cue-geometry.safe.json)

On the held vectors in their full space, the mutual eight-neighbor graph has **9,952** edges between distinct families. Both endpoints agree on the final rule and requested role on **100%** of edges, while they agree on the required answer relative to the starting state on **51.44%**. Whole-family random reflections of the reference labels give **50.08%** answer agreement on the same edges. At this graph scale, directions group by the prompt’s roles and instruction more than by the answer. This concerns the measured prompt graph. [Graph registration](CUE_GEOMETRY.md)

## What the readout learns

![Signed candidate margins at each of the eight cue combinations for the original E5 reader and four fitted heads](../../../docs/demo/media/english-cue-readout.png)

[Vector score map](../../../docs/demo/media/english-cue-readout.pdf)

The original E5 dot reader gets **49.98%** of individual views right. At update 256 the matched affine, SiLU, shifted-odd and cubic heads are between **49.96% and 50.07%**. Their average held score pattern does not alternate with the correct candidate across the eight states. The shifted-odd minus ordinary SiLU difference in held pointwise learning-curve area is **+0.008 pp [−0.020, +0.039]**. The registered complete-family contrast is zero for every fit. The interval for that contrast collapses on the measured cohort, so it cannot quantify uncertainty on arbitrary new prompts. The independent 102-family role gives the same zero complete-family result. The same-weight odd-term removal preserves those zero full-family counts.

The separate-effects representation, which supplies the fitted heads with the three first-order prompt displacements, also yields zero complete families for their full scores. The isolated shifted and cubic additions do solve ten and seven of the 4,096 held fit–family evaluations, respectively. That small trace disappears when the other score terms are restored. The measured regime includes a fixed dimension-48 query chart, retaining **61.62%** of the fit query variance, and unit projected article differences. The conclusions concern the matched heads, exact instructions, and frozen encoder at this fit budget. The previous generated study supplied the independent factor directions directly. These English prompts require the encoder and the readout to retain the relevant correspondence across passages. [Generated comparison and interactive model geometry](../three_factor_query_binding/RESULT.md)

## Verification and replay

All four original HotpotQA source panels authenticate against their archived commitments. Exact publisher IDs, normalized title aliases and normalized displayed passages are disjoint across fit, development and the two held roles. The source articles are reused project artifacts. The newly appended instruction and the paired fits are specific to this study. The fit and development encoder receipt preceded two identical fit locks. The held receipt binds that fit lock, and independent replay of both saved fit archives gives byte-identical metrics from the shared held encoder tape.

| Artifact | SHA-256 |
| --- | --- |
| Fit and development encoder receipt | `8d37c57bee28f35cdc0c641d24fffaff6f20045f4f6ca35c99c0127b08510095` |
| Fit lock | `89ba04801db06525c8a443c2356d549e3c74682377e6f67af301067ae5607721` |
| Held encoder receipt | `e146a6693e82d3954c6d4678c57e7e1e3b93f1a9d53c3458241bd8b7a376010f` |
| Held metrics before compression | `12bb6634e83de420b35089a675c44ecc19947011e7daee238e9567a873b87c4f` |
| Full-space cue graph | `5098d7cdf1f2127ce6bffce1aeef4aea34a23a776e8498f1750fa1412217a6f4` |

Use the pinned local model archive and authenticated binding fixture paths with [prepare.py](prepare.py), then the fit and held phases in [run.py](run.py). The [fixture](fixture.py) validates the signed factorial construction, projection, exact affine failure under isolated cues, and intervention geometry. Public files release numerical summaries, with source texts and embedding rows in their existing workspace custody.
