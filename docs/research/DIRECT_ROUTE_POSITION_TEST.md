# Does supervised routing follow a shifted bridge?

Direct supervision selected an annotated earlier bridge on 99.65% of audited protected heads at 8K while endpoint accuracy fell. Most bridge mentions on the held-out 2Wiki panel occur close to the prompt prefix. This diagnostic tests a training-selected positional control and moves the same evidence to a block outside that initial distribution. [Matched result](DIRECT_ROUTE_SUPERVISION.md#matched-hpg-results)

Select one fixed optional block by maximizing annotated training-question coverage. Break a tie by lower index. Preserve the usual first, current and preceding blocks and the total eight-block budget. At inference the pin uses only its fixed block index. Compare the endpoint-only weights with normal protected routes, the same weights with the static pin, and the direct-supervised weights with normal protected routes.

Construct two re-encoded versions of each frozen question. Keep the same question prefix, endpoint suffix, evidence tokens, background tokens and overall width. In the shifted version, move the earlier bridge after the first eight blocks of header and background. The bridge moves exactly 512 tokens. Compute its new gold block indices from tokenizer offsets. The original 2Wiki scores remain in the separate direct-route report.

Report 4K and 8K mirrored accuracy and actual bridge hits by layer, including linked and unlinked results. The primary diagnostic is the change in route-trained 8K bridge hits under the shift, compared with the same change for the endpoint-only adapter. Track the drop in addressability that a fixed-position oracle predicts and the observed performance under the static pin. This evaluates trained behavior. It does not select a new checkpoint or train on the diagnostic prompts.

Lean verifies the exact block-address shift and the coverage limit for any fixed pin over disjoint translations. Learned routes can select additional blocks, so the fixed-pin bound applies to that positional component. [Positional coverage proof](PositionCoverage.lean)

## HPG result

![Paired endpoint transfer effects and 8K bridge-hit versus accuracy comparisons](../../results/general_benchmarks_evidence_loss/evidence-transfer-position.png)

The left panel compares endpoint supervision by corpus and reader. The right panel follows the same three routing policies before and after moving the bridge on the second 2Wiki holdout. [Plot source](../../scripts/plot_kam_evidence_transfer.py)

The training-selected optional pin was block one, containing a labeled bridge block on 74 of 128 training questions. On the 128 re-encoded evaluation questions it overlaps the early target on 104 cases and the shifted target on zero. The measured hit fraction below averages all 32 query heads in layers 8, 16 and 24. The classification metric is mirrored endpoint accuracy over the same three seeds.

| Width | Policy | Early hits | Shifted hits | Early accuracy | Shifted accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | Endpoint-only, normal protected | 16.18% | 12.82% | 67.97% | 66.41% |
| 4K | Endpoint-only, fixed pin | 82.70% | 10.76% | 72.40% | 64.58% |
| 4K | Route-trained, normal protected | 99.92% | 24.63% | 50.00% | 51.30% |
| 8K | Endpoint-only, normal protected | 31.06% | 18.08% | 52.86% | 53.65% |
| 8K | Endpoint-only, fixed pin | 86.35% | 15.68% | 56.51% | 55.21% |
| 8K | Route-trained, normal protected | 99.66% | 24.76% | 43.75% | 44.79% |

At 8K the bridge shift reduced route-trained coverage by 74.91 points and endpoint-only coverage by 12.97 points. The prespecified difference was **−61.93 points [−64.28, −59.46]**, with all three seeds negative. The route-trained minus endpoint-only accuracy difference was −9.11 points [−16.67, −1.56] early and −8.85 points [−16.41, −1.30] after shifting. Linked and unlinked coverage changes had similar direction. The 4K paired coverage contrast was −71.93 points [−74.51, −69.24].

The early fixed pin improved 4K accuracy by +4.43 points [0.52, 8.33]. Its 8K early gain was +3.65 [−0.78, 8.07]. Its shifted accuracy effects included zero at both widths. The all-head loss therefore learned strong location-sensitive coverage on this source distribution, and the measured accuracy loss persisted after the location changed. The randomized-placement follow-up can test whether varying position at fit time removes that dependence. [Position protocol and layer-wise outcomes](../../results/general_benchmarks_evidence_loss/direct-position-summary.json)

CPU preparation job 53264117 froze both widths. All six evaluations finished on HPG RTX PRO 6000 using jobs 53266052 and 53267683. The paired intervals resample question families conditional on three seeds. [Frozen fixture](../../results/general_benchmarks_evidence_loss/direct-position-manifest.json) · [Original signed scores and bridge hits](../../results/general_benchmarks_evidence_loss/direct-position-outcomes.json.gz)
