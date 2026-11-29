# Does supervised routing follow a shifted bridge?

Direct supervision selected an annotated earlier bridge on 99.65% of audited protected heads at 8K while endpoint accuracy fell. Most bridge mentions on the held-out 2Wiki panel occur close to the prompt prefix. This diagnostic tests a training-selected positional control and moves the same evidence to a block outside that initial distribution. [Matched result](DIRECT_ROUTE_SUPERVISION.md#matched-hpg-results)

Select one fixed optional block by maximizing annotated training-question coverage. Break a tie by lower index. Preserve the usual first, current and preceding blocks and the total eight-block budget. At inference the pin uses only its fixed block index. Compare the endpoint-only weights with normal protected routes, the same weights with the static pin, and the direct-supervised weights with normal protected routes.

Construct two re-encoded versions of each frozen question. Keep the same question prefix, endpoint suffix, evidence tokens, background tokens and overall width. In the shifted version, move the earlier bridge after the first eight blocks of header and background. The bridge moves exactly 512 tokens. Compute its new gold block indices from tokenizer offsets. The original 2Wiki scores remain in the separate direct-route report.

Report 4K and 8K mirrored accuracy and actual bridge hits by layer, including linked and unlinked results. The primary diagnostic is the change in route-trained 8K bridge hits under the shift, compared with the same change for the endpoint-only adapter. Track the drop in addressability that a fixed-position oracle predicts and the observed performance under the static pin. This evaluates trained behavior. It does not select a new checkpoint or train on the diagnostic prompts.

Lean verifies the exact block-address shift and the coverage limit for any fixed pin over disjoint translations. Learned routes can select additional blocks, so the fixed-pin bound applies to that positional component. [Positional coverage proof](PositionCoverage.lean)
