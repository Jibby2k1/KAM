# What a dense window inherits from earlier sparse layers

On eight held-out PG-19 books, restoring the dense key–value states removed 57.07% of projected attention error when a final query was already allowed to read densely. Restoring the dense query alone removed 32.32%. The ordering reversed in the first ten layers, where restoring the query removed 84.10%. The measurements use a fixed SmolLM2-135M checkpoint.

## Recombine the three inputs to the same dense read

Run the full reader twice on each matched 4,096-token window. In one trajectory, all layers run dense causal attention. In the other, all layers use the protected shortlist. Record the post-rotary query and key tensors and the value tensors before attention at each layer. Then evaluate all eight combinations of query, key and value sources for sixteen evenly spaced query positions in the final 512 tokens. Every recombination uses the same exact causal dense read and output projection.

Compare the projected result to the all-dense tensor combination. The dense read on the fully sparse trajectory isolates error propagated through the inputs to attention, since that recombination can see every eligible key. Restoring one or more inputs tests their contributions at a fixed layer and query. The recombinations operate on recorded states, without feeding a mixed result into the next layer.

Normalize squared projected error by the dense output energy in each book and average over books. The results pair the same eight evaluation books from the head-allocation study. The all-dense tensor read matched the sampled native output within 0.000020 before projection. [Matched checkpoint, books and head study](HEAD_SELECTIVE_FLASH.md)

| States restored from the dense trajectory | Normalized projected error | Fraction of all-sparse-state error removed |
| --- | ---: | ---: |
| None | 3.12270% | Reference |
| Query | 2.11344% | 32.32% |
| Key | 2.94625% | 5.65% |
| Value | 1.53403% | 50.88% |
| Query and key | 1.56117% | 50.01% |
| Query and value | 0.60745% | 80.55% |
| Key and value | 1.34061% | 57.07% |
| All three | 0.00000% | 100.00% |

Restoring keys and values removed 24.75 percentage points more error than restoring the query alone [16.71, 31.71], with the interval resampling the eight books. In layers 1–10, the query removed 84.10% and keys plus values removed 26.69%. In layers 11–20 the rates were 28.44% and 56.91%. In layers 21–30 they were 27.91% and 60.10%. With later-layer queries and keys still from the sparse trajectory, restoring values alone removed 54.32% of projected error.

A final window can restore full access while reading states already produced by sparse attention. The crossover shows that much of the residual attention error in the middle and late layers depends on those stored states, especially values. The proposed follow-up should compare matched continued training and attention allocation before the final window as well as the window's width. A live window changes later layers' inputs. The current interventions measure local projected error in one checkpoint. [Layer- and query-window comparisons](QUERY_WINDOW_TRANSFER.md) · [Matched continuation receipts](SPARSE_ADAPTER_RECOVERY.md)

[Frozen comparison and per-book values](../../results/general_benchmarks_pretrained_sparse_local/state-swap.json) · [State-swap implementation](../../scripts/audit_kam_attention_state_swap.py)
