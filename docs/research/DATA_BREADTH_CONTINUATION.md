# More distinct data at the same training exposure

One pass over the broader tape improved development prediction in each
of three seeds compared with four additional passes over the original
tape. Mean development loss fell from 2.26604 to 2.25647 bits per byte.
The paired gain is 0.00957 [0.00451, 0.01434], with a lower bound just
short of the prespecified 0.005 margin.

| Evaluated source | Gain from broader data (bits per byte) | 95% interval |
| --- | ---: | ---: |
| Development | +0.00957 | [+0.00451, +0.01434] |
| Web | +0.00731 | [−0.00064, +0.01324] |
| Congressional reports | +0.02281 | [+0.00647, +0.03724] |
| Federal Register | +0.01420 | [+0.00396, +0.02555] |
| UK statutory instruments | +0.00618 | [−0.00856, +0.01847] |
| RFC technical text | +0.02042 | [−0.00627, +0.04194] |
| Supreme Court opinions | +0.00198 | [−0.00627, +0.01149] |

The development row is the primary endpoint. The other six intervals
form a separate simultaneous family on already evaluated sources.
Congressional reports and the Federal Register show lower loss.
The broader point estimates favoring the new tape on the other four
diagnostics have intervals spanning zero.

![Learning curves and endpoint gains for one pass of a broader tape versus four additional passes of the original tape](../demo/data-breadth-continuation.png)

## What changed in the model and the data

The 65,536-window tape preserves all 16,384 original windows and adds
49,152 from 12,168 previously unused hosts. Screening covers earlier
fit, development, and evaluation text with normalized exact 64-byte
overlap, and the tokenizer is unchanged. The target-token frequency
distributions of the original and added text have a Jensen–Shannon
divergence of 0.00051 bits. Broader sampling still changes which
examples the model sees and how often it sees them.

Mean input residual effective rank at the endpoint was 1.076 on the
broader tape and 1.078 on the replay tape. Output rank reached 1.310
and 1.303. The final RMS movement of true-target logit margins was
3.10 on both arms on the fixed probe. These diagnostics show closely
matched coarse trajectories. They leave particular representation changes
and their role in the loss gain open.

![Input and output residual effective rank and probe margin movement through broader-data and replay training](../demo/data-breadth-geometry.png)

All models start from the same three paired rank-four checkpoints,
restart AdamW and train for 8,192 added updates. Each scores 16 MiB
of target text. The replay sees 7,906,752 target tokens, and the
broader tape sees 7,899,949. Mean optimizer time is 51.32 seconds
for replay and 52.50 for the broader tape on the tested RTX6000 GPUs.
Array 55040301 completed all six fits. Independent arm-first and
difference-first aggregation agrees on every interval. A transfer
claim for this data recipe remains open.

[Aggregate effects and trajectories](data-breadth-continuation-aggregate.json) · [Data audit](capacity-scale-data-audit.json) · [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/fc9850dff5e2d0f8f776efe41b24a1c49556cfc5/sample/10BT)
