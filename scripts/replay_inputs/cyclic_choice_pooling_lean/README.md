# Exact three-view packaging for six-way Social IQa pooling

E354 is a registered fixed-score reanalysis of E350. The prospective quality decision was sealed before assessment outcomes were opened. The formal package and generated fixtures do not open a result, gold key or raw source item.

## Mathematical results

The explicit even layouts 012/120/201 and odd layouts 021/102/210 exhaust the six permutations of three choices. Each triple exposes every original answer exactly once in every displayed slot. A nonempty equally weighted balanced set needs a positive multiple of three views. Any three distinct layouts balanced for every answer belong to the same parity. These statements distinguish actual balanced triples from just three presentations.

The exact real pairwise margin under pure additive slot bias equals the candidate-content margin in either triple and in the six-view aggregate. Arbitrary layout-wide common shifts cancel as well. The proof directly reuses KAM’s ChoiceRotation and checks its source SHA-256 044ccd191cbf062d90f6c3127c41974eafea78e8ec78b0c99c4b534726921581. No duplicate theorem count is attributed to that dependency.

For aligned triple score vectors E and O, define the six-view center M=(E+O)/2 and the parity residual R=(E−O)/2. Both triples strictly select w exactly when M[w]−M[r] > |R[w]−R[r]| for **every** rival r. For the earliest-original tie rule, weak inequality is permitted against a later rival. Against an earlier rival it remains strict. A boundary equality forces at least one pairwise tie. A larger residual reverses at least one comparison. The explicit example E=(3,4,0), O=(3,0,4) has unique center winner 0 while both triples lose to different rivals.

All conclusions fix the candidate identity mapping, the exact equal-weight aggregates and the specified tie rule. They do not identify a model layer, data mechanism, real-dataset quality difference or GPU latency.

## Replay

Run with Lean 4.23.0, a built Mathlib v4.23.0 checkout, and Python 3.11 with NumPy.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```

The replay checks Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6 and source digests, then compiles the dependency, proof and audit with all warnings treated as errors. The audit covers 17 new named theorems using only propext, Classical.choice and Quot.sound. The fixture independently tests the 20 distinct triples, 512 exact additive logit tables, 4,096 three-way parity configurations and 512 explicit matched-group bootstrap draws. It deliberately distinguishes a generated float64 tie from the exact rational ranking and checks that a numerical mismatch disables the joint promotion gate. The pure arithmetic helper has no source, scorer or network interface. It does not constitute the owner-level E350 custody replay.

The frozen evaluation expects both balanced triples and every one of seven model slots to meet the accuracy and agreement gates. Choosing the better-looking parity on this cohort is outside its scope. Compare presentation counts. A measured serving-speed claim would require a separate timing experiment.
