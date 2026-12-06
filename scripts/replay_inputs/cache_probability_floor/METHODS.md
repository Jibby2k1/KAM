# Protect the full distribution and test the provenance of cached values

A cache can hurt a prediction even when the correct byte is still present. The preceding Wikipedia stress test traced 83% of the added loss to this situation. Two different responses address it. A probability floor bounds harm with any proposed ranking. A record verifier attempts to improve the ranking itself.

Let P be a fixed base distribution and Q a cache-assisted proposal. Choose a retained fraction ρ, between zero and one. Keep at least ρP for each byte. The remaining probability, 1−ρ, is distributed in proportion to the positive surplus of Q above the floor. This leaves a valid distribution with a pointwise loss increase of at most −log ρ relative to P. The floor applies to a missed byte and to an available byte that the cache ranks poorly. When Q already satisfies all of the floors, the repair returns Q exactly.

## Worked example

Take P = (0.50, 0.30, 0.20), Q = (0.68, 0.30, 0.02) and ρ = 0.80. The floors are (0.40, 0.24, 0.16). The third byte lacks 0.14 probability. The positive surplus available in the first two bytes is (0.28, 0.06). The repair takes probability from those two bytes in that ratio and returns about (0.565, 0.275, 0.160). Exactly 0.14 of total probability moves, the minimum needed to satisfy the deficient third coordinate. A uniform base mixture returns (0.536, 0.300, 0.164), also satisfying the floor and moving 0.144. Lean checks the normalizer, the pointwise bound, identity on feasible proposals, and minimum probability mass moved. Total variation is half the absolute-coordinate distance when the distributions have equal mass. The TV minimum concerns proximity to the proposal in probability space. Which method gives better next-byte likelihood is tested separately. [Lean proofs](ProbabilityFloor.lean) · [Axiom audit](lean-verification.txt)

The floor can be computed without enumerating every byte on each query. Group the distinct emitted bytes, apply the positive-surplus term to them, and add one exact aggregate term for the complement. Every byte outside the support has the same proposal-to-base multiplier. A separate dense 256-way replay checks the sparse computation on 128 actual targets per domain and edit condition.

## What the verifier sees

The query-only verifier scores a supplied byte from its likelihood at the query, other votes in the current bank, match length, and age. The source-aware verifier additionally evaluates the supplied byte under the causal prefix that preceded the original record. It receives neither the unedited byte on an edited trial nor the held outcome. This arrangement probes whether information from the old prefix helps when direct rereading is unavailable.

Both conditions freeze the candidate set for a given input, membership probability, and total distant vote weight. Changing the verifier only reallocates weight among the distant records. Candidate membership can differ between the native and shifted input because the supplied values themselves differ. For each far record, the classification comparison matches the same position and key context and asks whether the verifier favors the observed record value over a substitute. All substitutes were already in the causal past. Candidate preference accuracy and end-to-end likelihood measure different things. [Registered design](PROTOCOL.md)
