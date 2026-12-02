# Explicit supervision for contextual evidence addresses

The matched generated study crosses a widened dot or learned-bank decoder with affine or SiLU query/key maps. Each model fits answer-only, true slot supervision, or equal-weight supervision on another slot. All **60** L4 fits see the same number of labels within their paired seed and receive 2,048 updates. The added objectives use the same three second-block head terms. [Preregistered data and controls](PROSPECTIVE_E322.md)

## Development decision

No architecture or geometry has a seed that passes all three width-48 thresholds. The joint release is **0/5**, with four required. The true-address arms average **66.22–66.51%** first-bit accuracy and **0.00–1.20%** strict equality across the four families. Their gates require 85%, 55%, and a 15-point strict-equality gain over their own answer-only control. Each answer-only strict-equality mean is zero at width 48. Both new held widths remain unopened. The original E301 held role remains closed.

| Width-48 family | Strict equality, answer-only | True address | Sham address | True-slot mass, answer-only | True address | Sham address |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Widened affine | 0.00% | 0.05% | 0.00% | 7.28% | 16.26% | 15.72% |
| Widened SiLU | 0.00% | 1.20% | 0.00% | 6.98% | 16.25% | 15.73% |
| Bank affine | 0.00% | 0.00% | 0.36% | 8.02% | 16.26% | 15.73% |
| Bank SiLU | 0.00% | 0.00% | 0.26% | 7.66% | 16.26% | 15.74% |

Both auxiliary objectives substantially increase aggregate second-block mass on the true address slots. That mass barely separates true and sham supervision under the same evaluation. The outcome points to a distinction between putting more weight on record positions and resolving the record relevant to the requested alias. The earlier exact address intervention gives a separate causal mechanism result on frozen readers. [External address intervention](../contextual_operand_access/README.md)

At width 80 the top strict-equality point estimate is 14.32% for widened SiLU with true address labels. The registered gate is decided at width 48, and both subsequent held widths remain sealed. The result applies to a generated fixture and the original training budget.

## Receipts and independent readback

HPG L4 canary 53796994 admitted the experiment. GPU array 53801259 ran all 60 fits, and CPU job 53801260 wrote the development seal. The [independent replay](replayed-decision.json) checks the full paired roster and every registered threshold from the archived scores. Both input roles and fitting objectives are verified before any held generator can run.

```sh
receipt=$(mktemp)
gzip -dc development-v1.safe.json.gz > "$receipt"
python3 -B verify_development_e322.py "$receipt" 32b80784743aa1b138b7800173230c8dd7186406b7455ffa5d3f856bbd431f80
rm "$receipt"
```
