# Maximal within-stratum header reassignment

For a finite stratum of (n) slots, let (m) be the size of its largest class of exactly equal anchor bundles. Count a slot as changed when the assigned bundle differs in value from the original. Moving to a different occurrence of the same bundle contributes zero. Any within-stratum donor permutation changes at most (min{n,2(n-m)}) slots. The E636 construction places each bundle's occurrences in one contiguous block and takes the donor (m) slots forward modulo (n). Lean proves that this changes exactly (min{n,2(n-m)}) slots for any order of the blocks. The corresponding fixed count is (max{0,2m-n}). Empty strata are harmless when represented by the empty slot type.

The upper bound uses the set of slots outside any one class. Every changed slot either starts outside that class or receives a donor from outside it. Both sets contain (n-m) slots when the class has size (m). For attainment, set (d=n-m). An unwrapped advance by (m) cannot stay within an interval of length at most (m). A wrapped advance moves the position backward by (d), so each block of length (t) keeps exactly its final (max{0,t-d}) slots fixed. Any block other than a chosen largest block has size at most (d). This covers repeated largest sizes, one-block strata and exact half coverage.

The Lean receipt also checks the score consequence for the full inventory. For a fixed query and deterministic independent candidate scoring, if the unchanged recipient fields are the stratum and the transferred fields are the bundle, the intervention score equals the donor's score at that source ordinal. The unordered score multiset is consequently identical. Stable ordinal tie-breaking can change the ordered source identities, and support attached to a recipient stays a recipient property. The maximum is for exact structural bundle changes. Tokenization can identify distinct rendered carriers, and the result supplies no lower bound on token-level movement, score movement, ranking changes or learner benefit.

E636 orders blocks by a pinned hash and resolves hash ties with the exact canonical bytes. The theorem requires only contiguous classes in the temporary donor order. The original physical slot order is restored by indexing the permutation through that order. The paired row and column labels travel together. Neither the theorem nor the generated replay reads any claim, label, score, native source row or data export.

## Replay

Use built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0 and Python 3.10 or later.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

The generated replay enumerates all 512 ordered compositions through nine slots, and all 347,742 ordinal permutations for the 128 compositions through seven slots. It also checks 64 generated banks and 320 strata against unchanged renderer source. Its independent checks preserve exact score multisets and exhibit different stable ranks after ordinal reindexing. The Lean audit checks all eleven public theorem statements with warnings treated as errors and permits only the standard axioms `propext`, `Classical.choice` and `Quot.sound`.

## Source lineage

E636 `PROSPECTIVE_E636.md` SHA-256 `ad3f19047e6b56857e93e518b352642c6307c2fa719077c2cd4b9219806a12ac`.

E637 generated-only `render_e637.py` SHA-256 `c6c60bd2b1f3db875653e4588e92dc14f3bdbb0f9ca9e478eb85c0dc1a2f3e7b`, included verbatim as `pinned_render_e637.py`.
