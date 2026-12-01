# E161 · Remaining work in the TabFact prefix trie

On the 48 frozen held native tables, the exact per-table trie reduces unpadded token positions by **17.97%** and depth-weighted causal query/key pairs by **21.02%** beyond the once-per-table cut. Most remaining reuse is already within the original B4/B2 groups. A separate trie per original group leaves only **2.46%** of its positions and **2.92%** of its pairs for sharing across groups.

| Method | Unpadded token positions | Causal query/key pairs |
| --- | ---: | ---: |
| Full independent views | 386,854 | 118,389,820 |
| Maximum common cut per original batch | 121,190 | 41,056,345 |
| One whole-table prefix | 53,258 | 21,524,290 |
| Whole-table prefix and claim-mirror sharing | 45,034 | 17,624,089 |
| Whole-table prefix and separate batch tries | 44,793 | 17,512,296 |
| Ideal distinct full-prefix trie | 43,689 | 17,000,342 |

The fixed 64-token equal-length sibling schedule increases logical dispatches from **243 to 925**. It yields 474 B1, 451 B2, and zero B4 calls. Ragged sibling packing reduces this to 706 calls while increasing carrier work to 45,449 positions and 17,824,710 pairs. Removing the cap still gives 923 and 704 calls for the respective packing rules. Both arithmetic thresholds pass. The dispatch check misses, so the scoped sibling-only hardware replay does not meet the registered planning rule. A fused implementation that batches different parents would require separate work and a numerical parity check.

Each exact processed prefix contributes one position. A node at absolute depth \(d\) contributes \(d\) causal interactions. This counts the work of materializing exact decoder prefix states. It establishes neither a wall-time lower bound for arbitrary kernels nor floating-point score equivalence across devices. Within a batch, preserving labels and source ancestry does not dictate how to implement KV storage or branch dispatch.

The CPU replay uses only the label-free E155 token wires and the frozen 16/48 table assignment. It checks all 1,046 input token arrays byte for byte by walking exact trie ancestry. A separate lexical longest-prefix pass gives identical totals and exactly reproduces the old padded geometry arithmetic. An independent explicit-prefix-set fixture checks 16,383 binary request rosters and a generated interior-terminal case. No model scores, labels, timing records, token arrays or row identifiers enter this package. [Protocol](PROTOCOL.md) · [Aggregate](aggregate-v1.json)

## Replay

Use Python 3.11. The public verifier needs no source rows. Use the authorized private E155 source directory only for the full replay.

```sh
python3.11 -B verify_public.py
python3.11 -B profile.py --fixture
python3.11 -B profile.py --prior "$FROZEN_E155_TOKEN_SOURCE" --output "$PRIVATE_NEW_AGGREGATE"
cmp aggregate-v1.json "$PRIVATE_NEW_AGGREGATE"
```
