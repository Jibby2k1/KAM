# Can a recurrent memory state learn from ordinary next-token loss?

In the controlled cue experiment, the model was shown which markers mapped to which records. Here we remove the supplied mapping and ask the model to learn from the next token. A recurrence can read any earlier visible token, but the memory receiver asks it a narrower question. When a causal count cache assigns the same kind of lexical support to several tokens, which one should get more probability?

Each learned model gives a score to the older prefixes and redistributes probability within the same positive suffix class. The query uses the visible current prefix. An older key uses the state just before its proposed token was emitted. The cache retains each class's total mass, and a zero initial gain reproduces the count predictor. The GRU starts with a high update-gate bias. The two scan encoders share their dimensions and initialization, and combine their intermediate signals by addition or elementwise multiplication. Each model has a matching sham trained after rotating its scores among candidates in the same class. The decoder continues training in all arms.

![Training curves and final effects. All three direct reads improve, and all endpoint gains fall below the required two millibits per byte.](../demo/native-recurrent-address.png)

*Left: fixed-decoder improvement over each model's own count read on 32 development hosts. Light lines are individual seeds. Right: paired differences on all 128 development hosts with 95% host-bootstrap intervals.*

## Matched results

Three seeds per arm share the same decoder and optimizer start within seed and the same 1,024-update tape of 2,097,152 target bytes. Only the 128 already-open development hosts are used for this decision. They contribute 32,768 bytes and 15,396 tokens, of which 1,781 (11.57%) have the correct output token in a class the recurrence can change.

Improvements are in millibits per byte with paired 95% host-bootstrap intervals, averaging the three fits within each host. Positive differences favor the named model.

| Learned state | Perplexity | vs. trained count | vs. separately trained shuffle | vs. own count read | vs. own rotated read |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retention-initialized GRU | 22.2291 | +0.428 [−0.031, 0.876] | +0.573 [0.138, 1.008] | +0.665 [0.384, 0.944] | +0.848 [0.412, 1.288] |
| Additive scan | 22.2138 | +0.892 [0.481, 1.300] | +0.958 [0.560, 1.340] | +0.330 [0.110, 0.541] | +0.538 [0.188, 0.894] |
| Signed-product scan | 22.2369 | +0.190 [−0.235, 0.618] | +0.966 [0.496, 1.420] | +0.544 [0.304, 0.786] | +0.768 [0.381, 1.167] |

The separately trained count predictor reached **22.2431** perplexity. The three shuffled models reached **22.2479** (GRU), **22.2453** (additive), and **22.2686** (signed).

## What learned to help

All three fixed-decoder edits show the learned scores help prediction where the receiver can use them. For GRU, replacing the learned read with its own count read removes 0.665 millibits per byte. That is larger than the 0.428 improvement of the complete GRU over the separately trained count control. Those are different comparisons: the decoder also changes during training. For additive, the learned read explains 0.330 of the 0.892 complete-model gain. Other copyable targets account for +0.771 millibits per byte of the complete gain even though the read edit cannot move their probabilities at fixed decoder weights.

The signed scan trails the additive scan by 0.702 [0.297, 1.107] millibits per byte on the complete predictor. The signed model's direct read helps in each seed, even as two of its three complete models fall behind trained count. This is evidence that learned state scores can carry useful predictive information under the constrained receiver. The controlled cue result did not forecast a signed advantage on ordinary text.

The preregistered criterion required all four contrasts to reach +2 millibits per byte, with a positive paired interval and positive gain in all three seeds. No arm qualified, so the Federal and encyclopedia model outcomes stay sealed. The intervals measure host variation among these archived inputs. They do not establish independent transfer, effects across arbitrary seeds, or performance at larger pretraining budgets. The encoder parameter counts match. Compute differs by family.

## What the recurrence identity says

For an affine state coordinate with the same gates and writes after an edit, the remaining effect is the initial edit times the product of the intervening gates. At a constant gate of 0.982, roughly one percent of that isolated perturbation remains after 256 steps. An edit in the first scan stage can also change later writes in the second. The bound applies to one coordinate with fixed later writes and gates. [Lean proof](RecurrentPrefix.lean)

All 21 matched fits (HPG array 55221823) and three fixture jobs (55221512–55221514) completed successfully on the RTX 6000 partition with zero new Bala reservations. The fixtures verify prefix causality, equal-start predictions and finite actual updates. The endpoint receipts verify equal data order, exposure and archive denominators. The [aggregate results](NATIVE_RECURRENT_ADDRESS_RESULTS.json) include training ages, per-seed effects, checkpoint hashes and the copy-stratum decomposition.

The [frozen leverage replay](RECURRENT_READ_LEVERAGE.md) measures how much of the achievable within-class gain reached the next-token prediction.
