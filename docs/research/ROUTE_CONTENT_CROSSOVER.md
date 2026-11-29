# Does the learned route follow the bridge or its position?

Position-diverse training recovered routing coverage at fixed unseen displacements. The shifted bridges still occupied a narrow band of block positions within each test. Swap content between two far, independently assigned sites to measure whether the route follows the annotated passage when absolute position cannot explain the crossover. [Fixed-displacement result](MUSIQUE_ROUTE_POSITION_TRANSFER.md#matched-hpg-results)

Reuse the locked 64 native MuSiQue questions and exact earlier bridge span. Remove that span from its original location using equal-length reference filler. Set two sites by a fixed question hash, choosing shifts of 20–40 or 58–78 blocks. Place the original bridge and an equal-length native reference span at the two sites with the same exact earlier-passage header. Use one orientation and its swap. Keep the full token multiset, prompt prefix outside the edited region, final question and both answer suffixes fixed across orientations. Use a homologous block target at each site. The bridge body comes from the native evidence. The foil body is contiguous reference filler and can include unmarked relevant content.

Evaluate original position-fixed route supervision and position-varied endpoint-only and all-head supervision on the same three protected-reader seeds. Read actual final-tile shortlist membership for both target sites at layers 8, 16 and 24. Measure the within-position hit difference when the bridge replaces the foil, averaged over the two sites. A fixed position-only route gives zero difference. The primary varied route comparison requires a mean at least 10 points, a paired family 95% interval above zero, and positive estimates in all three seeds. Report separate sites, linkage, cases where both groups remain selected, and mirrored endpoint accuracy in both orientations. Treat the crossover as a mechanism test on the reused panel.

## Matched HPG results

CPU job 53286661 verified all 64 exact token swaps and shared headers. The earlier site began at tokens 1,327–2,605, and the farther site at 3,759–5,041. Nine GPU evaluations scored identical prompt pairs for the three checkpoint recipes and three seeds.

| Training recipe | Within-site bridge hit advantage | Earlier site | Farther site | Mirrored accuracy, bridge earlier / farther |
| --- | ---: | ---: | ---: | ---: |
| Fixed-position endpoint and route | +1.36 points [0.70, 2.01] | +1.56 | +1.15 | 50.00% / 47.92% |
| Varied-position endpoint | +2.42 points [1.52, 3.36] | +2.19 | +2.65 | 51.04% / 51.56% |
| Varied-position endpoint and route | **+40.70 points [37.99, 43.24]** | +38.63 | +42.77 | 46.35% / 49.48% |

The varied all-head recipe passed its primary mechanism gate. The seed point estimates were +51.85, +19.55 and +50.70 points, and the family-paired interval was above zero. The effect was +39.03 points for linked and +42.37 for unlinked questions. Layer contrasts for layers 8, 16 and 24 were +9.48, +58.24 and +54.37 points. The fraction selecting both sites was 2.99% with the bridge earlier and 11.82% with the bridge farther for the varied all-head recipe, versus 0.16% and 0.09% for varied endpoint-only. The endpoint comparison retained its accuracy deficit at both orientations.

The swap shows the route responds to passage content at the same location, on these questions. The two bodies can differ in style, bridge-like cues and relevance. A swap between two real bridges, where relevance flips with the question, can test whether the route responds specifically to the requested evidence. [Input certificate](../../results/general_benchmarks_evidence_loss/route-content-manifest.json) · [Paired summary](../../results/general_benchmarks_evidence_loss/route-content-summary.json) · [Hashed outcomes](../../results/general_benchmarks_evidence_loss/route-content-outcomes.json.gz)
