# Matrix-free proposal for raw one-query evidence ranking

This first construction tests a single matrix on the original 772 MASH-QA pairs, with each query scored independently against its original candidate bank. It uses all target labels to construct the matrix. The target is strict ordering of each question's exclusive evidence ahead of the other question's exclusive evidence. Shared and background positions enter the separately reported stable complete@5 check.

| Residual | Exact strict endpoints out of 1,544 | Exact strict pairs out of 772 | Pairs also complete@5 |
| --- | ---: | ---: | ---: |
| Full | 1,343 | 578 | 54 |
| Rank at most 64 | 1,136 | 412 | 40 |
| Rank at most 16 | 708 | 188 | 17 |

The fixed numerical search gives constructive lower bounds under exact dyadic checks. A later dense proposal certifies strict raw ranking on all 772 with one full residual. [E506 exact aggregate](receipts/capacity.safe.json) · [Source](E506_SOURCE.tar.gz) · [Stronger construction](../mashqa_raw_joint_certificate/README.md)
