# One-token teacher alignment control

P assigns the one-token teacher a current-token ID from another document. Neither the decoder input nor the next-token label changes. Use the same saved assignment for every fit. Each source and document fold contains 4,096 windows of 150 prediction slots. For each of the eight groups we permuted all 614,400 slots using PCG64 seeded with [47013, group]. Each same-document assignment exchanged donors with a randomly sampled valid assignment whose two documents both differed from that document. This repair enforces the exclusion but carries no claim of uniform sampling over all admissible permutations.

The generation script checks the training and fold hashes against the previous study, verifies distinct document identifiers and reconstructs the folds. It checks each donor permutation, excludes same-document donors and compares all 2,046 token counts in every group. All 4,915,200 slots changed donor document. The current ID changed on 4,899,793 slots (99.686544%). Identical IDs arise naturally from repeated tokens.

For fixed fold f the current-token teacher is a deterministic function of the ID. Equal ID counts therefore preserve the exact multiset of teacher distributions and their mean entropy in each group over a full pass. Individual minibatches can differ. Alignment to the target, true-label mass and entropy after mixing with the hard target can change. One fixed shuffle does not measure uncertainty across random permutations.

Run `python -B perm.py` locally in the private archive with NumPy 2.4.6. A second invocation reconstructed and checked the saved array, producing an identical log. See perm.log for hashes, including donor maps in little-endian signed 64-bit order.
