# E413 · Pool compatible masked batches across layout groups

For a fixed padded attention family and width, a B8 batch carries at most eight real rows and at most seven full-width rows. E407 proves the exact minimum under these conditions. Combining two layout groups cannot increase that minimum. If both groups are limited by total occupancy, or both by full-width rows, their pooling saves at most one batch. With complementary counts the saving can grow. For any integer k, the full-only group (56k, 0) requires 8k batches and the short-only group (0, 8k) requires k. Pooling them requires exactly 8k batches.

The theorem counts batches under explicitly shared width and mask family. Scoring different layouts in the same physical batch requires an independent floating-point check. Only views already ready at the same decision barrier can be pooled. Giving the same optimization to the full-layout comparator matters for deciding relative speedup.

The exact fixture independently enumerates attainable padded batch states. It checks all 65,536 pairs of input counts below 16 and confirms both same-bottleneck controls. [Parent packing proof](../masked_b8_packing_lean/README.md) · [Axiom report](lean-audit.txt) · [Enumerated fixture](exact-fixture.safe.json)
