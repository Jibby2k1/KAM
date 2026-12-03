# E543 · What a causal donor can change at the cue

A causal decoder embeds each token at its own fixed position, then projects each row's normalized state to Q, K and V. The layer update receives the row's own state, its query and the ordered K/V list permitted by the fixed causal mask. The model holds the layer functions, absolute positions, extra mask rules and positional metadata fixed between the two carriers. Row-local normalization, rotary rotation based on fixed positions, the residual and a row-wise MLP fit these premises.

Lean checks two depth limits.

- Equal tokens through the cue give equal K and V at that cue after any number of earlier layers. Every permitted row for a query in that prefix lies in the same prefix, so each successive layer sees the same ordered K/V inputs. A single later-only edit is an explicit corollary.
- At layer zero, the cue token alone fixes its own K and V once its local embedding and positional metadata are fixed. An earlier edit with the cue unchanged can start affecting the cue only after a causal layer has advanced its state. A difference in layer-zero cue K/V therefore requires a changed cue token under the stated conditions.

## Exact sharp example

Use the two-token carriers \((0,0)\) and \((2,0)\), with the cue at row 1. Embed \(a\) as \((1,a)\), take identity row normalization, and set \(Q(1,a)=(1,0)\), \(K(1,a)=(1,a)\), and \(V(1,a)=a\). From the cue the dot products to both permitted rows are exactly 1. The softmax therefore assigns \(1/2\) to each value. Add its scalar read to the second residual coordinate at the cue.

| Cue quantity | Earlier token 0 | Earlier token 2 |
|---|---|---|
| Layer-zero key, value | \(((1,0),0)\) | \(((1,0),0)\) |
| State after first attention | \((1,0)\) | \((1,1)\) |
| Layer-one key, value | \(((1,0),0)\) | \(((1,1),1)\) |

The example uses a genuine softmax with shared nonzero logits and an exact causal read. A generated fixture also masks the earlier row, which removes this constructed first-layer effect. Whether an earlier edit reaches the cue depends on the mask and the layer's projections.

## Proof boundary

E543 proves causal donor observability. The [compaction theorem](../causal_visible_compaction_lean/README.md) separately concerns physical row removal with preserved positions. The [first-attention alias theorem](../first_attention_alias_rank_lean/README.md) concerns ranking with frozen first queries and keys. E543 does not require deleting or renumbering rows. It applies to exact deterministic arithmetic under the stated architecture and input metadata. Physical batch layout, BF16 drift, content semantics and a uniquely responsible model location remain separate empirical questions.

## Replay

The package contains 17 warning-free Lean 4.23.0 theorems and an independently generated rational replay. The fixture includes the exact two-token witness, a masked predecessor and later-only control, and 4,096 generated suffix-edit tapes under varying fixed masks.

Use built Mathlib 4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.10 or later.

~~~sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
~~~
