# Does delivering the right evidence change what the reader uses?

Position-diverse route supervision made the shifted evidence easier to reach. Reader accuracy continued to trail the endpoint-only fit. Moving extra attention weight to a selected bridge had little effect on the mean answer margin. This study changes the bridge address or the values read from it with the reader's training frozen. [Position-diverse route training](DIRECT_ROUTE_POSITION_TRAINING.md#matched-hpg-results) · [Earlier mass intervention](GROUPED_READ_MASS.md#matched-hpg-results)

The diagnostic replays 128 archived 2WikiMultiHopQA questions at 8,192 tokens, with the bridge shifted by 512 tokens. Each question appears in both answer orders. The three endpoint-only Llama 3 8B fits and the intervention at the final query in layer 24 are frozen. The address control replaces the same optional shortlist slots with background instead of an annotated bridge block. The value control keeps the oracle shortlist, queries, keys and positions intact. On matched heads it substitutes same-token Flash values at the bridge or at a background block. Block counts match. The size of the resulting change in the head write can differ. [Registered protocol and code](../../scripts/replay_inputs/oracle_value_path/PROTOCOL.md)

With the selected keys and weights fixed, the exact real-valued change in a head write is \(\sum_{t\in B} p_t(v_t^{\mathrm{Flash}}-v_t^{\mathrm{protected}})\), where \(B\) is the edited block. A scalar readout of that change is bounded by the mass on the edited block times the largest absolute scalar donor difference there. This is the fixed-weight case of the verified key–value identity. The GPU experiment uses the native BF16 read and separately measures the final answer. [Lean identity and bound](../../scripts/replay_inputs/attention_kv_interaction_lean/README.md)

## Matched HPG results

All 128 questions were jointly eligible across the three seeds, for 384 question–seed pairs and 768 answer presentations per arm. Both native baseline margins reproduced their archived values exactly. Every same-slot self transplant reproduced the original terminal logits bit for bit. The primary score requires a correct answer in each option order. Earlier position work classified an example by its mean signed margin across the two orders. That earlier metric and individual-presentation accuracy are included for continuity. NLL is normalized over the two answer options. [Aggregate receipt](../../scripts/replay_inputs/oracle_value_path/assessment.safe.json) · [Secondary accuracy counts](../../scripts/replay_inputs/oracle_value_path/secondary.safe.json)

| Read | Both orders correct | Pooled-margin accuracy | Individual accuracy | Two-option NLL ↓ |
| --- | ---: | ---: | ---: | ---: |
| Full Flash | 25.26% | 54.43% | 56.77% | 0.74301 |
| Original protected | 18.23% | 51.56% | 49.61% | 0.88883 |
| Background address | 17.71% | 50.78% | 48.83% | 0.88786 |
| Oracle bridge address | 17.97% | 50.26% | 48.96% | 0.88873 |
| Oracle address + Flash bridge values | 17.97% | 50.78% | 49.22% | 0.88688 |
| Oracle address + Flash background values | 18.49% | 51.04% | 49.22% | 0.88871 |

| Paired comparison | Both-orders change, points [95% interval] | Signed gold margin change, logits [95% interval] |
| --- | ---: | ---: |
| Oracle address over original protected | −0.26 [−1.30, +0.52] | −0.00085 [−0.00570, +0.00399] |
| Oracle address over background address | +0.26 [−0.78, +1.30] | −0.00146 [−0.00529, +0.00220] |
| Flash bridge values over oracle address alone | 0.00 [−0.78, +0.78] | +0.00403 [+0.00073, +0.00732] |
| Flash bridge values over Flash background values | −0.52 [−1.56, +0.52] | +0.00354 [+0.00024, +0.00684] |

The bridge insertion reached an average of 50.69 additional head instances out of 64 across the two orders. The value swaps matched 53.57 head instances, with changed writes in 53.05 for bridge and 52.96 for background. The mean per-head L2 change was 0.00087 for the bridge swap and 0.00368 for the background swap. The bridge values moved the mean margin slightly toward the gold answer. They produced the same 69 correct question–seed pairs as the gold address alone and two fewer than the background value swap. On the pooled-margin metric the bridge values gained two pairs over the oracle address alone. The background value swap scored one pair higher than the bridge value swap.

The prespecified decision required a five-point both-orders gain against each value control and at least 50% both-orders accuracy with full Flash. Neither condition cleared. Full Flash scored 35, 60, and 2 strict successes out of 128 in the three fits. The weak reference and the single layer and query position limit this result to the tested intervention. The learned correction and matched dot comparison remained conditional. Separately, neither literal 2Wiki fact-swap source met the disjoint split sizes. A source-only WikiSQL check qualified 32 fit, 12 development, and 48 held groups for a structured lookup test. [2Wiki source gates](../../scripts/replay_inputs/oracle_value_path/FACT_SWAP_QUALIFICATION_RESULTS.md) · [WikiSQL source receipt](../../scripts/replay_inputs/oracle_value_path/wikisql_fallback/README.md)

HPG canary 54022337, GPU replay array 54022338 tasks 0–2, and CPU reducer 54022339 completed. The initial launch 54021779 stopped before model execution on a missing PyArrow dependency. The successful runs used Joel Harley and UF-DSI allocations. The study used zero Bala GPUs.

The follow-up uses exact WikiSQL fact swaps to check whether the same Flash reader follows the supplied evidence before intervening. [WikiSQL competence and layout controls](WIKISQL_GOLD_FLASH.md)
