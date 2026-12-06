# Separate cache membership from ranking

The preceding experiment found that two cache readers ranked candidates about equally well once the answer was present. Their overall likelihood differed because one reader increased the probability that the answer was anywhere in the cache. That suggests giving those two decisions different models.

Let S be the set of bytes emitted by any cache record and let b be the base model's total probability on S. The membership model outputs q, the new probability that the next byte belongs to S. For bytes in S, the system redistributes q according to a normalized combination of the base model and the frozen vote over cache records. Every other byte retains its relative weight in the base model and receives the common scale factor (1 − q) / (1 − b). Both conditional distributions sum to one, so the complete prediction sums to one.

The new gate adds a signed correction to log(b / (1 − b)). A negative correction lowers confidence in membership, and a positive one raises it. Its input features describe observable support and voting agreement. Binary log loss learns the membership probability using the observed byte only as the outcome. The conditional read is fitted previously on different responsibilities and kept frozen here. The comparisons include a monotone isotonic calibration of b, an intercept-only correction, additive features, and a nested version with two product features.

## Worked loss bound

Suppose the base puts 60% of its mass on cached bytes. An unseen byte outside that set has 10% probability. Raising membership to 70% changes the unseen byte to 7.5%. Its loss rises by log(.10/.075), about 0.288 nats.

A per-byte budget of 0.15 nats instead caps membership at 1 − (1 − .60) exp(−.15), about .656. The same unseen byte keeps at least about 8.61% probability. The algebra holds for every positive-probability byte outside the cache. Bounding q from above is equivalent to a lower bound on the multiplicative factor for misses. Zero budget prevents increases in miss loss and still allows decreases in membership when the model finds the cache unreliable. [Lean proof](MembershipFloor.lean) · [Compiler and axiom audit](lean-verification.txt)

The guarantee does not decide how much budget gives the best held score. We vary the budget while keeping the data and candidate set fixed, report overall byte loss, calibrated membership and maximum individual miss cost, and repeat scoring after a causal perturbation of selected values. The shift advances the recorded successor by one byte in half the eligible distant slots and leaves it in the observed past. [Registered experiment](PROTOCOL.md) · [Holdout source receipt](tape-receipt.json)
