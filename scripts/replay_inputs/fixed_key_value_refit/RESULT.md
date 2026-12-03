# Direct fixed-key fitting recovers trained radial writes missed by a KL refit

The same-key forward-KL refit misses every trained radial write at the registered full-write tolerance. Optimizing a same-key dot query for the value vector recovers **460 of 768** assessment views. Among the **552** views that exhibit a measurable KL and local write difference, it recovers **315**. These are numerical constructions on original prepared keys and values. The unsuccessful searches leave feasibility unresolved.

## What is fixed

The run captures actual eager FP32 probabilities, prepared keys, contracted values and output projection on the original causal mask. There is no extra fixed positional bias. The three head sites were selected using earlier commissioning geometry and evaluated on the archived E697 input carriers. It reuses those carriers as a label-free diagnostic. It does not open the independent E703 assessment role.

For each view, fit the forward-KL-optimal row and use it to initialize a deterministic damped Newton search over effective dot queries. Then independently recompute the proposed scores from the captured keys and sum their weighted values. Every match must retain positive full support and satisfy the pre-OV maximum coordinate error \(10^{-9}+10^{-8}\max(1,\|U_{\rm native}\|_\infty)\). The write target is computed from the normalized actual native probability row. The separate projected-write and stock-output checks use the original head geometry. [Prospective comparison](PROSPECTIVE_E704.md) · [Solver and generated replays](numeric/README.md)

| Seed and first-block head | Direct match, all views | Direct match, qualified views | Direct match in both worlds, qualified families |
| --- | ---: | ---: | ---: |
| 791513, head 0 | 125/256 | 93/209 | 29/95 |
| 791543, head 1 | 174/256 | 120/188 | 48/87 |
| 791553, head 2 | 161/256 | 102/155 | 40/68 |
| Pooled fixed sites | **460/768** | **315/552** | **117/250** |

There are zero KL-refit matches under this same full-write criterion at all three sites. The direct matches cover 184/384 model-by-family pairs when both worlds are required over the full roster. All 460 independently reissued FP64 matches also pass the separate 1% post-OV threshold relative to commissioning stock RMS.

Closer value writes can come with less similar probability rows. Across all assessment views, seed 791543 has median forward KL 0.00497 nats for the probability refit and 0.02611 for the direct-fit proposals. The median projected write error relative to commissioning RMS falls from 1.245% to about \(4.2\times10^{-8}\%\). This matches the distinction between the two objectives. The result does not make either of the two queries uniformly preferable for a different value map.

The local theorem's outward-certified radius is positive in all 768 views. The largest such radius is approximately \(1.63\times10^{-9}\) in the recorded write units, and no native target lies within its certificate. Every numerical match is therefore a construction beyond that sufficient radius. A solver budget stop and a target outside the certified radius leave global reach open. The physical GPU captures the stock head. The candidate same-key writes are reissued numerically in FP64, with no edited FP32 decoder or suffix forward in this study. [Pooled count and error receipt](aggregate.safe.json)

HiPerGator job 53978550 ran on one Joel RTX PRO 6000. It reproduced all three original commissioning counts and completed 960 stock-approved captures across both roles. Only pooled statistics left HiPerGator. The original aggregate SHA-256 is e046633739ce0f96832f8230e09210e0a9aaef142265063173350f78f63ad7f8.
