# Mathlib premise banks with exact role assembly

This source qualification uses three new home files from the pinned Apache-2.0 Mathlib 4.23.0 cache. Order filters, matrix determinants and multiplicative subgroups were chosen before examining proof terms. The earlier list rotation, binomial coefficient and finite-set powerset files stay excluded from all roles.

Lean provided 448 public theorem values. Two independent expression traversals agreed on the named constant references. Compiler range metadata and the corresponding source identifier verified 426 declarations, and none of those relied on `sorryAx`. Local extraction took 14.84 seconds. This follow-up accepts both documented Lean 4.23 location encodings, one with an optional parent-declaration section. The recovered identifier ranges agreed exactly with the earlier compact parser on the matrix file.

A bank contains one target and eight candidate theorem statements, including one witness. Every candidate must precede the target within the same file and namespace. The witness is directly referenced by the target proof term and absent from the target type. Each of the seven controls has no direct occurrence in the target proof or type. Controls match the witness on proposition-head class, a one-binder tolerance and the fixed kernel statement-size ratio. These are structural difficulty proxies. All bank roles are disjoint at the declaration level.

## Result

| Home source family | Ordered valid declarations | Targets eligible at 8 | Exact banks at 8 | Exact at 8 with unique direct Mathlib dependencies | Exact banks at 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Order filters | 259 | 67 | 15 | 14 | 6 |
| Matrix determinants | 78 | 23 | 6 | 5 | 1 |
| Multiplicative subgroups | 89 | 9 | 2 | 2 | 0 |
| Total | 426 | 99 | 23 | 21 | 7 |

The primary gate required at least 12 ordinary eight-candidate banks in total and at least three per family. Multiplicative subgroups remained below the family floor even with exact assignment, so the gate missed. The sixteen-candidate sensitivity found no compatible subgroup witness with 15 controls.

The stricter eight-candidate sensitivity uses at most one selected target proof per directly referenced theorem from a Mathlib module. The joint three-family optimum is exactly 21 under that additional restriction. New home declarations are distinct and no direct cross-home references appeared, including to the three earlier qualification files. Each pair of new families still shared five to eight direct Mathlib theorem identities before strict selection. The sensitivity controls direct named proof references and leaves transitive, definitional and topic dependence possible.

The integer model uses one binary choice per target–witness pair and one per compatible control, with the exact bank size and all-role disjointness constraints. The integer upper bounds met the independently rejoined realized counts in all ten cells, including the structural-zero subgroup sensitivity. Four generated fixture cases matched exhaustive enumeration. A separate replay reproduced all 448 source rows and every non-timing result, including the deterministic bank commitments.

Only count-level receipts and source-verification code are present. No scored examples, theorem roles, theorem statements or proof terms were exported. The [prospective reader split](future_reader_split.md) fixes what BM25 and future structural or learned readers could observe, and distinguishes use in one checked proof from executable applicability.

## Verify and replay

Run `python3 -B verify_public.py` here for the count-only commitments and fixed decisions. Use Python 3.11, SciPy 1.17.1 and the exact Lean, Mathlib and cache artefacts pinned in `protocol.json` to rerun the source checks. The previous [statement-premise source package](../mathlib_direct_premise_source/) supplies the independently checked proof-term traversal and compact ordering verifier.

```sh
mathlib=/path/to/pinned/mathlib
toolchain_bin=/path/to/pinned/lean/bin
work=/path/to/new/private/mathlib-source-preflight
python3.11 -B capture.py --repo "$mathlib" --toolchain-bin "$toolchain_bin" \
  --parent ../mathlib_direct_premise_source --work "$work"
python3.11 -B assemble.py --repo "$mathlib" --parent ../mathlib_direct_premise_source \
  --capture-dir "$work" --out "$work/aggregate.json"
```

The work directory contains source reference rows used only for the feasibility audit. Leave it outside the repository. This package qualifies the source and bank assembly boundary. Reader comparison and proof applicability remain separate future experiments.
