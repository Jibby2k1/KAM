# Which training path carries the address-supervision benefit?

The [larger matched run](../RESULT.md) gains next-token likelihood even when its memory branches are bypassed. To locate a cause during training, we intervene only on how the address loss can update the shared model. That loss always trains the query and key projections. We independently allow or detach its gradient into the contextual state used as a query and into the token embeddings used as keys. The regular next-token objective, model architecture, parameter count, data order, and hard attention inference rule are shared in all four arms. Each arm sees 8,388,608 targets per seed and uses three paired seeds.

The key embeddings are tied to the decoder's input and output token representations. The query path can also reach input embeddings through the contextual stack. The experiment isolates where the auxiliary gradient enters these shared components. It does not separate the later effects of tied parameters or optimizer co-adaptation. CPU and HPG qualification verify identical initial forwards, the same selected addresses and known-label sets, identical ordinary language-model gradients, and bitwise reproduction of the original complete update.

## Native development panel

The comparison uses 196,608 next-token targets from 1,383 indexed native validation host groups. These are distinct from the larger run's held native test. All choices use the fixed final checkpoint.

| Shared path receiving address gradients | Bypassed decoder NLL | Full NLL | Full perplexity | Eligible recovery |
| --- | ---: | ---: | ---: | ---: |
| Both | 6.37297 | 5.72965 | 307.86 | 39.57% |
| Key embeddings only | 6.38117 | 5.73730 | 310.23 | 39.39% |
| Query state only | 6.41287 | 5.76359 | 318.49 | 37.70% |
| Neither | 6.42524 | 5.77419 | 321.88 | 37.77% |

Both average path effects clear the registered native bypassed-NLL threshold. Each effect averages its change with the other path enabled and detached. Intervals below resample both hosts and training seeds.

| Native factorial effect | Bypassed NLL gain | Full NLL gain | Eligible recovery |
| --- | ---: | ---: | ---: |
| Query | 0.01029 [0.00682, 0.01327] | 0.00913 [0.00596, 0.01265] | +0.06 pp [−0.18, +0.31] |
| Key | 0.04199 [0.00807, 0.07284] | 0.03542 [0.00753, 0.06145] | +1.74 pp [1.43, 2.09] |
| Interaction | −0.00417 [−0.03859, 0.02509] | −0.00294 [−0.03535, 0.02044] | +0.24 pp [−0.13, +0.63] |

Enabling the key path contributes the larger point estimate and also raises eligible recovery. The direct key-only versus query-only bypassed-NLL difference is **0.03170 [−0.00322, 0.06022]**. That comparison leaves the ordering uncertain across seeds. Its average gain and the paired key-path test answer different questions.

## Opened source diagnostics

Across the previously scored books and federal regulations, the key path saves **0.05009** and **0.02590** nats/token in full next-token NLL. Both joint intervals exclude zero. The external bypassed decoder effects are less resolved, with joint intervals crossing zero in both genres. Query-path full-NLL effects remain unresolved in these two panels. Fresh transfer is a separate requirement for the mechanism claim.

The [frozen design](PROTOCOL.md) and [aggregate output](summary.json) give every registered main effect, simple contrast, interaction, and checkpoint. HiPerGator jobs 54418238 through 54418241 qualified, trained, sealed, and scored the comparison. The [figure script](plot.py) reproduces the curve and contrasts from the public aggregate. Host-level score receipts remain in private research storage.

## Related evaluations

- [Original dot and shifted-label anchors on this native validation panel](ANCHORS_RESULT.md)
- [Independent CPython and Julia transfer](manuals/RESULT.md)
- [Frozen input, decoder, and output component swaps](embedding-use/RESULT.md)
