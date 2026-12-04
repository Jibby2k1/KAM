# Original training positions can supply one common matched continuation pool

The replay reconstructs all three original training schedules and matches all six published exposure hashes. It counts free positions in the original Wiki, code and math tokenizations after taking the union of consumed intervals across all three seeds. A window includes all 513 physical tokens used for its 512 next-token targets. Half-open intervals can touch at endpoints. [Exact aggregate](unused-window-capacity.safe.json) · [Original fit authority](../live_token_fit_loss/fit-authority.json)

| Domain | Aligned unused windows | Maximal gap-packed unused windows | Needed for one 256-update pool |
| --- | ---: | ---: | ---: |
| Wiki | 833 | 1,176 | 1,024 |
| Code | 1,776 | 2,157 | 512 |
| Math | 1,802 | 2,164 | 512 |

Wiki limits the old origin-zero grid to **208 complete 4/2/2 updates**. Packing 513-token intervals locally from the start of each free gap raises the exact positional capacity to **294 complete updates**. That supports 256 updates with a common pool shared across the three seed pairs. If each seed must receive a separate pool with no intersection, the corresponding caps are **69** and **98** updates per seed. The paired comparisons can share an exposure plan across seeds while keeping their originally distinct initializations and training histories. Content identity across positions and overlap with evaluation witnesses need a separate check before assigning actual windows.

A gap of length \(g\) fits at most \(\lfloor g/513\rfloor\) disjoint complete windows. Consecutive packing reaches that count, because the final packed endpoint is no larger than \(g\). The exact sum over free gaps establishes the arbitrary-origin ceiling. Lean checks the capacity equivalence, the sum bound, the fitting of packed windows and their endpoint disjointness, and the capacity for a fixed per-update mixture. [Checked arithmetic](formal/WindowPackingCapacity.lean) · [Axiom audit](formal/lean-axioms.txt)

The CPU replay uses the original published tokenization lengths and schedule specification. It computes only counts from the regenerated start offsets. A second run gives a byte-identical receipt with SHA-256 **7739b75c47ece68fb1b3f8d048f01326214c3fdb8d67d94660124dff1d830c25**. The fixture compares its algorithm with exhaustive small-stream packings. [Public Llama manifest](../../../results/general_benchmarks_factorial/llama3-token-manifest.json) · [Original schedule geometry](../../../results/general_benchmarks_live_token/training.json) · [Replay program](count_unused_windows.py) · [Generated checks](fixture_count_unused_windows.py)
