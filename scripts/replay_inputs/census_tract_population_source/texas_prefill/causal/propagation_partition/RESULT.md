# The prompt and assistant states interact after an early Texas row edit

Hold the layer-16 colon in `Answer:` at stock. Split all earlier residual states into the **98-token prompt region** through the last numeric token of menu option C and the **six assistant tokens** between that position and the colon. Independently copy each region from the same host's stock or early-edited run. These four native suffix replays repeat the exact 24 propagation counties and all **864** target-changing mirrored pairs. The original propagation study fixed the new partition question and supplied both endpoint anchors. [Registered comparison](PROSPECT.md) · [Prior colon experiment](../propagation_native/RESULT.md)

## Both regions contribute to the mean answer margin

With the other region at stock, copying the prompt region adds **13.216 logits** to the donor-minus-host margin. Copying the six-token assistant bridge adds **2.163 logits**. Both gains exceed the same-region controls that begin with an early swap of another changed row. When the prompt region already carries the edit, the bridge adds **4.909 logits**, so the two-region interaction is **+2.746 [1.721, 3.771]**. Both regions together move the margin by **+18.125**. Both stock-context contributions pass the registered comparison. Neither region meets the registered 0.25-logit equivalence criterion to the complete complement.

| Registered contrast | Native logits | Simultaneous 95% interval |
| --- | ---: | ---: |
| Prompt region with bridge at stock | +13.216 | [12.191, 14.241] |
| Prompt region minus generic early-row control | +12.192 | [11.167, 13.217] |
| Prompt region with bridge edited | +15.962 | [14.937, 16.987] |
| Assistant bridge with prompt at stock | +2.163 | [1.138, 3.188] |
| Assistant bridge minus generic early-row control | +2.019 | [0.994, 3.045] |
| Assistant bridge with prompt edited | +4.909 | [3.884, 5.934] |
| Interaction | +2.746 | [1.721, 3.771] |
| Interaction minus generic early-row control | +2.675 | [1.650, 3.700] |

The eight intervals use a single maximum-centered-error family across 20,000 whole-county bootstrap draws stratified by printed row. Every county retains all repeated views, both host directions, both early arms and all four corners.

## Exact choices show partial transfer

| Edited regions with the colon fixed at stock | Two-way exact donor switch, all pairs | Among 518 established full early switches | Reproduces an earlier colon-restored donor switch, among 241 |
| --- | ---: | ---: | ---: |
| Neither | 0/864 | 0/518 | 0/241 |
| Prompt only | 112/864 | 111/518 | 107/241 |
| Assistant bridge only | 0/864 | 0/518 | 0/241 |
| Both | 241/864 | 241/518 | 241/241 |

The prompt region changes an average of **56.5** represented token states at norm **17.32**, and the assistant bridge changes its six states at norm **3.98** for the early target edit. The comparison uses each region's native displacement and size. The positive interaction describes the measured hybrid states with the colon held at stock. The repeated county role supports mechanism localization within this assay. More localized or norm-matched interventions on separate families are needed to assess circuit concentration and generalization.

## Verification

The GPU array **54278042** ran on three non-Bala RTX PRO 6000 GPUs with raw jobs **54278148**, **54278149** and **54278042**. The run completed **15,552** main forwards, **48** support forwards and **12** exact head reprojections. Every stock and colon-restored anchor matched the earlier native BF16 choice scores and unrestricted top token. CPU grade **54278346** verified current and prior shards before opening the owner-side orientation. Its safe aggregate SHA-256 is **950d4b4e97b5a603d60b39d132e01d8a5f5381dd830a1303390a430b972f3110**. The earlier reserved confirmation remains sealed. [Exact aggregate and execution receipts](partition-grade-54278346.safe.json)

[Course figure](https://www.raulv.dev/KAM/results.html#texas-prompt-bridge) · [Figure replay](plot_texas_partition.py) · [Three-region follow-up](../propagation_cube/PROSPECT.md)
