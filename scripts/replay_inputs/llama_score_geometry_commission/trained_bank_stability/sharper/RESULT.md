# Sharper write-gap bounds on frozen Llama banks

The same generated inputs, checkpoint and attention heads give 12 fixed banks. The radial write is the target and all dot queries within a Euclidean ball about the stock query are the competitors. Keys and values are rounded on a grid of spacing 1/512. The one head-output projection is rounded on a grid of spacing 1/4096. The target and competing writes use the same rounded operands.

| Radius as a fraction of the stock query norm | Earlier bound transported to rounded bank | Sharp bound transported to rounded bank | Direct quadratic bound on rounded bank |
| ---: | ---: | ---: | ---: |
| 0.1% | 12/12 | 12/12 | 12/12 |
| 0.2% | 11/12 | 12/12 | 12/12 |
| 0.5% | 4/12 | 11/12 | 12/12 |
| 1% | 0/12 | 4/12 | 12/12 |
| 10% | 0/12 | 0/12 | 0/12 |

The table counts positive lower bounds. At 1%, the four positive transported bounds were all from layer 30. The direct rounded-bank bound remained positive in all three sampled layers. Its mean lower bound was 0.73065 in post-projection Euclidean distance, compared with 0.17098 for the sharp transported bound. All methods left every case unresolved at 10%.

Transport subtracts a target drift allowance and a uniform competitor drift allowance from an original-bank lower bound. It uses score oscillation and the centered projected value radius. The direct method instead recomputes the scalarized local derivative and the key-diameter curvature remainder on the rounded bank. Both cover the query ball under their real-arithmetic inequalities. The direct calculation uses the actual rounded operands. The replay uses ordinary FP64 arithmetic over represented operands. It covers one head-output block on generated inputs. [Sharp probability bound](../../../robust_write_gap/sharp/README.md) · [Direct query-ball bound](../../../bounded_fixed_key_write/README.md) · [HPG job 54006506](assessment.safe.json)

An outward rational replay subsequently verified the direct rounded-bank bounds on represented Llama operands. At 1%, all **12/12** rounded banks have certified positive gaps with smallest lower bound **0.04934**. At 10% all cases remain unresolved. [Outward replay, code and HPG receipt](outward/README.md)
