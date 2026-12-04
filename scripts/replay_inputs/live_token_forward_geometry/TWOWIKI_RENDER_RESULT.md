# 2Wiki exact render and within-article control capacity

The source audit establishes the capacity of the screened publisher-train compositional scope. The first stage has 47 linked and 238 unlinked rows after the archived project reservations. Exact mirrored rendering with gold and foil spans leaves 33 and 211 rows. A legal same-article negative control leaves 22 and 172 rows. Missing same-article matches account for 11 linked and 39 unlinked losses from the render-qualified set. [Pinned publisher data](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/tree/6ef4eb1bc94ca4a768bb86809fafe777ad795995) · [Publisher paper](https://aclanthology.org/2020.coling-main.580/) · [Source and render rules](TWOWIKI_RENDER_PROTOCOL.md)

| Eligibility stage | Linked-only components | Unlinked-only components | Mixed components |
| --- | ---: | ---: | ---: |
| Original source | 41 | 201 | 1 |
| Exact mirrored gold and foil | 29 | 181 | 1 |
| Also same-article null | 19 | 148 | 1 |

Component counts preserve the complete graph over admitted question text, displayed titles and displayed bodies. The separate eligible-only recomputation yields the same counts for this release. The previously registered balanced 96-per-stratum trial remains closed. The independent natural-mix design excludes the mixed component and requires an exposure audit before any score is collected. Its pre-exposure unlinked ceiling of 148 exceeds the inflated planning requirement of eight at the prespecified 0.25-point effect. These are source-capacity and design-precision facts. No model result was measured. [Prespecified precision check](TWOWIKI_PRECISION_PROTOCOL.md) · [HotpotQA calibration](DEVELOPMENT_NULL_RESULT.md)

HPG CPU jobs `54120597` and `54121534` each verify all source bytes, replay the original source census and produce the render aggregate SHA-256 `4cb98729a1d682541661cf74d511650683d42b08067e77a66c5bd3d0eafbc41d`. They use the original selector's last-occurrence behavior on duplicate displayed title strings. A previous attempt rejected duplicate titles before producing a result. The duplicate-title fixture verifies the matching behavior on invented inputs. [Safe aggregate](2wiki-forward-render-capacity.safe.json) · [Source driver](run_render_capacity.py) · [Renderer](render_null.py) · [Fixture](fixture_render_null.py) · [HPG wrapper](twowiki_render_capacity.sbatch)
