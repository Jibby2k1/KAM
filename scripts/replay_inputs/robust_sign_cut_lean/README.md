# How many wrong training comparisons can a held sign tolerate?

Assign each vertex an unknown sign. Each measured edge returns the product of its endpoint signs. A held query asks for the product between vertices `u` and `v`. Assume an adversary can silently flip at most `r` observed labels and erase at most `s` measured labels, with the erased sites disclosed. Each measured edge occurrence has its own coordinate, so the result also covers repeated observations.

## Exact target-specific threshold

Compare two possible sign assignments. Partition the vertices by whether their signs differ across the two assignments. A measured label changes exactly when its edge crosses that cut. The two held products differ exactly when their endpoints lie on different sides. Thus the distance between opposite held-label classes is the size `c(u,v)` of the smallest `u`–`v` separating cut. The classical cut-space code uses the same incidence construction. Here the relevant distance is the one between opposite values of a prescribed held comparison. [Bruck and Naor](https://www.wisdom.weizmann.ac.il/~naor/PAPERS/hardness_of_decoding_ieee_paper.pdf)

A damaged tape can be within Hamming distances `r` and `t` of two clean tapes exactly when those clean tapes differ on at most `r+t` coordinates. The necessity follows by the triangle inequality. For sufficiency, select at most `r` of the differing sites to copy from the second tape and copy the rest from the first. With the same radius on both sides, two opposite held products remain compatible after a shared erasure exactly when their retained separation is at most `2r`.

The held label is therefore determined under every allowed corruption **if and only if `c(u,v) > 2r+s`**. If the inequality fails, erase up to `s` crossing sites of a small cut and partition the remaining changed labels between the two clean tapes. This explicitly constructs one received tape compatible with both possible answers. Lean also checks existence of an exact decoder under the robust condition. The result is about information in the data. It makes no claim about efficient decoding or fitted optimizer behavior.

## Equal exposure can have different error tolerance

The original degree-two connected cycle identifies each held sign with clean supervision but permits a two-edge separating cut. One adversarial bit flip can make opposite held labels compatible.

The independent fixture constructs two 4-regular bipartite observation graphs with 8 query axes, 8 key axes and 32 measured comparisons each. The first joins two dense groups through two edges. The second uses four circular offsets. They share 18 unmeasured cross-group queries. Exhaustive cuts give separating size exactly 2 for all 18 in the first graph and exactly 4 in the second. Both graphs identify these signs in the clean case. The second remains identifiable after one arbitrarily placed flip while the first may become ambiguous. Every axis has four observations in both designs.

Binary synchronization research also studies noisy products, with different optimizer and noise assumptions. The finite threshold here can be used to establish what the recorded comparisons identify before analyzing a parameterized fit. [McRae et al.](https://arxiv.org/abs/2407.13407)

## Replay

Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.10 or later verify nine theorem statements and the independent fixture. The fixture checks all simple graphs on four vertices and three allowed erasure budgets, for 1,152 graph/target/radius checks and 37,908 received tapes. It separately enumerates the matched-degree cuts. No native data is read.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
