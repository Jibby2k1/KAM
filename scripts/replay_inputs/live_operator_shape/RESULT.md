# Late value maps leave the early span in both top-four arms

At updates 192–256, **96.50%** of squared normalized value-map movement for linear and **96.58%** for SiLU lies outside each fit's own plane from updates 64 and 128. These are averages over four fixed adapter sites in three matched fits. The paired SiLU-minus-linear contrast in outside-plane length is **+0.00000394**. The fixed-fit estimates are **+0.00009477, −0.00011086, and +0.00002791**. The contrast misses the registered +0.05 threshold and the requirement for a positive effect in every fit. [Protocol](PROTOCOL.md) · [Exact aggregate](operator-shape.safe.json)

![Late value-map motion separates into an early-plane leg and an outside-plane leg in both matched arms.](../../../docs/demo/media/live-operator-shape.png)

[Vector figure](../../../docs/demo/media/live-operator-shape.pdf) · [Plot source](plot_live_operator_shape.py)

The whole value map at one adapter site is $(UO)(VD)$. It applies the four heads’ value and output maps to one common normalized residual input before any token-specific routing weights. At each age, divide the whole map by its Frobenius norm. The update-192 to update-256 difference is a chord between two unit vectors in the space of matrices. Its distance from the plane of the first two unit maps measures late movement that cannot be explained by a linear combination of those two earlier shapes. [Worked projection and Lean audit](formal/DERIVATION.md)

| Mean over 12 fit-site pairs per arm | Top-four linear | Top-four SiLU |
| --- | ---: | ---: |
| Total normalized late chord | 0.07767474 | 0.07764868 |
| Component within the early plane | 0.01428498 | 0.01412811 |
| Component outside the early plane | 0.07632031 | 0.07632425 |
| Outside share of each squared chord, then averaged | 96.50% | 96.58% |

At every site, the two early unit directions are sufficiently independent for the projection. The smallest sine of their angle is **0.38145** across the experiment. The separate common-core and thin-factor methods agree to **1.23×10⁻¹⁴** in the normalized inner products and **1.40×10⁻¹⁵** in the squared outside-plane residual. The outside share ranges from **94.85% to 98.14%** over the 24 measured fit-site-arm combinations. These are finite motions of a shared-input value map with routing weights omitted. The result establishes a common late change in shape on these fits. It leaves causal evidence use, real-token response and the eventual training limit open. [Checked finite identities](formal/EarlyOperatorSpan.lean)

The earlier head-level report also lets us split endpoint displacement into scale and angle. Applying the checked distance identity to each head and averaging proportions gives an angular share of **81.25%** for top-four linear and **81.10%** for top-four SiLU at update 256 relative to update 64. That is a comparison on single head operators. The new outside-plane analysis uses the whole adapter operator and a different time interval. [Earlier trajectory](../../../docs/research/LIVE_TOKEN_OPERATOR_TRAJECTORY.md)

## Replay

CPU replays `54132626` and `54132554` finished in 34 seconds each on HPG and verified all 24 frozen checkpoints. The initial pair stopped before measurement because PyTorch stored the layer sequence as a tuple and its JSON receipt read it as a list. The repaired loader checks the same hashed bytes and compares the complete identities in canonical JSON, matching the historical loader. The two successful replays produced byte-identical aggregates with SHA-256 `1e6e9dcbfd2436079c794d1fe132868599333cfa82374605e21d46b0ebfc665c`. The CPU worker loaded adapter tensors and training identities. It opened no held outcomes and ran no inference or optimization. [Run instructions](README.md) · [CPU batch](shape.sbatch)
