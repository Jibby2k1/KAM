# Per-query sparsity and fixed memory give different results

The earlier shared rule reads 64 older records at a time. Across
a full 256-query window it touches **517–556 distinct old records
per layer** on average. A fixed 64-record bank chosen once
from the older text holds just **6 MiB** of older keys and
values across the later twelve layers, down from **71.9 MiB**
with all 767 old records. Its best tested rule recovers only
**22–27%** of unrestricted later-layer ordinary prediction gain
across the four panels. The query-adaptive rule previously
recovered **84–92%**. [Dynamic selection experiment](COMPACT_LATER_KV.md)

![Fixed-bank gain and the number of older records actually touched across recent queries](../demo/fixed-bank-comparison.png)

| Panel | Diagnostic targets | Fixed prefix-vote 64 gain | Fixed prefix-vote 256 gain | Dynamic shared 64 gain |
| --- | ---: | ---: | ---: | ---: |
| Web development | 23,680 | 0.01597 | 0.04691 | 0.04893 |
| Canada | 8,192 | 0.05297 | 0.14749 | 0.19756 |
| UK national audit | 8,192 | 0.04352 | 0.12437 | 0.14680 |
| Audit Scotland | 8,192 | 0.05398 | 0.16647 | 0.22690 |

Gains are ordinary next-token loss reductions against native short
context in nats/token. A fixed 256-record store uses 24 MiB
across the same twelve layers. These are measured older K/V
tensor sizes per sequence. Bank construction workspace and recent
K/V are outside this accounting. The packed attention consumer
receives only the selected older tensors. This is a storage-budget
comparison without a serving-speed measurement.

## Which older records make a good fixed bank?

All banks are built from the older prefix before reading recent
queries. They preserve the first position, use native BFloat16
keys and values, and keep all allowed recent causal links. At 64
records, we compared uniform and recent positions, greedy coverage
of key directions and joint key/value directions, and voting by
the prefix’s last 128 queries. The voting rule sums the weights
that native attention assigns to each record. It had the highest
ordinary gain among the fixed 64-record rules on all four panels.

On web development, the voting rule improves over uniform by
**0.01480 [0.01006, 0.02038] nats/token** overall and
**0.01002 [0.00454, 0.01618]** on the older-absent conditional
score. Rotating the stored value assignments while preserving
keys in the last layer costs **0.01655 [0.01278, 0.02050]**
overall and **0.02392 [0.01694, 0.03127]** conditionally.
On Scotland the last-layer rotation costs **0.00860**
ordinary and **0.01829** conditional nats/token, with both
intervals above zero. The fixed bank misses the registered
half-gain screen on web. All report panels were previously opened.

The geometry controls greedily add the record that most improves
the best available cosine similarity for each old position.
On web, the key-only rule attains mean mapped cosine coverage
**0.935** under that objective and changes ordinary loss by
**−0.00277 nats/token** versus short, in gain units. This
separates coverage of keys from finding values useful to future
predictions. Lean verifies the nonnegative, diminishing
marginal gains of the coverage objective. The guarantee concerns
that objective. [Lean proof](FacilityMarginal.lean) · [Axiom audit](FacilityMarginal.audit)

## How much would knowing the recent queries help?

To separate selection uncertainty from a fixed bank’s storage
constraint, select exactly 64 records from unrestricted attention
scores with different information available. The first-128-query
rule reads recent states before the scored positions and can then
replay the recent window with its fixed bank. The all-query
reference uses later query positions within the evaluation
window and serves as an offline diagnostic.

![Gain recovered by fixed banks with access to different query ranges](../demo/query-demand-comparison.png)

On web, warm selection improves over prefix-only voting by
**0.01331 [0.00926, 0.01787] nats/token** overall. On
Audit Scotland it gains **0.02633 [0.00553, 0.04306]**.
The warm bank retains 50.2% and 32.7% of unrestricted later
gain on those panels. The future-informed bank improves these
to **64.0%** and **48.7%**, respectively, and still trails
the dynamic shared read by **0.01159** and **0.10734
nats/token**, with paired intervals above zero for the dynamic
advantage. On the two panels, the warm bank retains about
**87%** and **83%** of the older attention mass assigned by
the unrestricted scored queries. Its Jaccard overlap with
the prefix-only bank is only **0.26** and **0.25**.
This warm construction uses the full older bank before
replay. It leaves a storage-bounded online bank unresolved.

The packed-dense and native later controls agree within **0.00193
nats/token** across both outcomes and all four panels. All
short, native and dynamic references match the original
scores to the recorded numerical tolerances. HiPerGator
arrays **55147344** and **55147586** completed these diagnostics.
[Web](fixed-kv-bank-web.json) · [Canada](fixed-kv-bank-canada.json) · [UK](fixed-kv-bank-nao.json) · [Scotland](fixed-kv-bank-scot.json) · [Web query demand](fixed-kv-demand-web.json) · [Scottish query demand](fixed-kv-demand-scot.json)
