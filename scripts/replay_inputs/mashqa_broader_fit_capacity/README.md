# How much disjoint MASH-QA fit evidence is available?

The training source contains 5,600 question rows in 2,533 source components. Replaying the historical paired-fit rule yields the original 235 training pairs. A broader same-inventory rule preserves distinct queries, nonempty exclusive evidence sets on both sides and at least two background rows. It allows shared evidence and unequal support arities. Within each component it chooses one eligible pair by a fixed hash order across physical source documents.

| Chosen structure | Components |
| --- | ---: |
| Equal support counts, shared support | 15 |
| Equal support counts, disjoint support | 204 |
| Unequal support counts, shared support | 107 |
| Unequal support counts, disjoint support | 1,014 |
| Total | **1,340** |

The census passes the 400-component planning floor and includes all 235 original components, with 107 historical pairs selected exactly again. It adds 1,105 components and changes the mixture of support structures. Moreover, 910 chosen pairs have a support union larger than five, so these pairs cannot be given one complete shared list of five. A future fit comparison must control which structure strata it samples and measure query or comparison coverage explicitly. The census opens neither tuning or held role payloads nor numerical feature, parameter or score arrays. [Fit-only receipt](receipts/census.safe.json) · [Source and generated checks](E509_SOURCE.tar.gz)
