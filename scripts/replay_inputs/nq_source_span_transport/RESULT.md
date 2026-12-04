# The original witness positions carry a substantial answer effect

At block 16, swapping the annotated witness states between the removed and sham versions transports **+0.906 [0.660, 1.152] nats per answer token**. Swapping the same-width editorial positions gives **−0.065 [−0.113, −0.025]**. The registered witness-over-editorial contrast is **+0.971 [0.725, 1.217]**. All three fixed SiLU-256 fits are positive for both primary effects. The result passes the development gate on **52 Natural Questions articles**. [Registered protocol](PROTOCOL.md) · [Exact aggregate](span-result.safe.json)

![Witness and editorial source-span effects with 95% intervals](../../../docs/demo/media/nq-source-span-transport.png)

[Download the vector figure](../../../docs/demo/media/nq-source-span-transport.pdf) · [Reproduce the figure](plot_nq_source_span.py)

## What the swaps change

Each host receives the other version's state at the same positions, keeping the rest of the prompt and decoder computation fixed at the cut. The signed measurement averages the gain when importing the witness into the removed host and the loss when taking it out of the sham host. At block 16 these are **+0.718** and **+1.094** nats per answer token, respectively. This tests native state banks at their original doses. The witness and editorial banks have the same token counts per article. Their post-block-16 mean displacement norms are comparable at **129.94** and **130.17** residual units, with no post-hoc dose adjustment or exclusions.

| Signed transport | Embedding cut, before block 1 | After the block-16 adapter |
| --- | ---: | ---: |
| Witness positions | +1.683 | **+0.906** |
| Editorial positions | −0.090 | −0.065 |
| Both sets | +1.593 | +0.832 |

Every one of the **312** embedding-union checks reproduces the opposite host's entire answer-likelihood vector bit for bit. At that cut the two separate swaps visit the same intact and double-edited inputs in opposite orders. Their signed transports sum to the unpatched contrast by construction. At block 16 the joint result is **+0.832 [0.586, 1.078]**, outside the prespecified zero-equivalence range. The witness effect is about **57%** of the full stock contrast on the pooled point estimates. All intervals quoted for the three registered block-16 statistics are simultaneous, while the editorial interval is pointwise. [Embedding identity](formal/EmbeddingComplement.lean) · [Paired score analysis](grade/span_statistics.py)

The single-row comparison at this cut previously placed both the pre-add state and adapter write at the last question token inside a ±0.05 equivalence range. The new result locates usable evidence in the set of original witness positions. It still allows evidence to travel through other positions or redundant paths. The swap also includes the backbone state at each source position. Establishing a SiLU advantage requires a matched linear comparison on independent articles. [Earlier question-row comparison](../nq_component_cube/RESULT.md) · [Why a later source transplant can differ from the donor](formal/DERIVATION.md)

## Execution

The owner recreated 66 registered span pairs across the 52 articles, with 180.31 witness tokens per article on average. HPG CPU issuer `54141066` verified the opaque mapping and exact archived source splices. GPU canaries `54141596_0`, `54141597_1` and `54141598_2` passed both source cuts at the two width extremes. GPU jobs `54141952_0`, `54141953_1` and `54141954_2` each completed in 210 seconds on RTX Pro 6000 GPUs under UF-DSI or Joel Harley. HPG CPU grade `54142465` completed in 16 seconds. The released aggregate SHA-256 is `32c86af1e04299803fd55ca197b1dead8c3c335e001a0f731e3f5a50850dcb5d`. [GPU batch](span.sbatch) · [Owner grade](grade/reduce_source_span.py)
