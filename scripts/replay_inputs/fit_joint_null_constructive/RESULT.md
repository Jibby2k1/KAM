# A rank-six residual hidden on the fitting banks

A shared score update can change scores when a query and a key contrast are paired independently, while leaving the ranked outputs of the original fitting banks unchanged. This construction uses the features of the 235 original MASH-QA fit components with 470 query occurrences. It uses no fit labels, trained weights, tune records, held records, or model execution. The target dose is the previously locked RMS of the independent product reference.

| Measurement | Certified result |
| --- | ---: |
| Rank of the exact product of the stored factors | At most 6 |
| Product-reference score RMS | 0.016480887247 to 0.016480887255 |
| Centered same-bank score RMS | At most 8.862 × 10⁻¹² |
| Maximum same-bank residual score spread | At most 1.347 × 10⁻¹¹ |
| Maximum same-bank softmax total variation | At most 6.735 × 10⁻¹¹ |
| Absolute off-bank shift on the certified contrast | At least 4 times the target dose |
| Original full stable rank lists and top-5 and top-25 lists unchanged | 470 / 470 |
| Within-bank pairs with an original strict order still strict in that order | 742,812 / 742,812 |

The exact counting argument has 2,304 coefficient dimensions and at most 2,244 explicit same-bank constraints after eliminating the 378 widest query occurrences. It guarantees a kernel in a fixed rank-at-most-six family. The numerical construction supplies one near-null witness under verified outward intervals and replays all original orders. The rank refers to the exact product of the two binary64 factor arrays. Neither result identifies the smallest possible rank or predicts a held ranking. [Exact dimension theorem](../fit_joint_null_lean/README.md) · [Original reference geometry](../fit_joint_nullity/RESULT.md)

HiPerGator job 53952393 completed in 39 seconds on two UF-DSI CPU threads. The result binds the construction protocol, prior fit reference and factor archive. The replay directory contains the source, generated fixture and safe aggregate. [Aggregate and arithmetic bounds](receipts/assessment.safe.json) · [Protocol](PROSPECTIVE_E640.md) · [Replay](README.md)
