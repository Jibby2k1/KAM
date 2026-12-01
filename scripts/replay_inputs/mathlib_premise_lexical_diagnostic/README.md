# Unfitted lexical retrieval on two Mathlib source files

A blind score producer compared BM25 with character 3–5-gram frequency cosine on the fixed 19-bank statement-only rehearsal. It sealed scores and both code hashes before the evaluator opened the proof labels. The query and each candidate consisted of canonical Lean type text. BM25 uses bank-local document frequency, distinct query tokens, (k_1=1.2) and (b=0.75). The cosine baseline uses no fitted weights. All scores use the locked precision and uniform fractional ordering inside ties.

Each bank ran in all eight slot rotations. The text scores were permutation-equivariant. Hash-permuted slot and fixed-slot controls matched exact uniform chance in every bank, giving Top-1 12.5%, Top-3 37.5% and MRR 0.33973. Exhaustive generated tests reproduced the tie-aware metrics in 324 configurations. A fresh replay reproduced the blind scores byte-for-byte and matched every metric.

| Scope | Banks | BM25 Top-1 | BM25 Top-3 | BM25 MRR | Char Top-1 | Char Top-3 | Char MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Filters, full | 14 | 57.14% | 85.71% | 0.7500 | 57.14% | 85.71% | 0.7048 |
| Determinants, full | 5 | 40.00% | 60.00% | 0.5601 | 40.00% | 60.00% | 0.5250 |
| Pooled, full | 19 | 52.63% | 78.95% | 0.7000 | 52.63% | 78.95% | 0.6575 |
| Filters, unique candidates | 13 | 53.85% | 84.62% | 0.7308 | 61.54% | 92.31% | 0.7436 |
| Determinants, unique candidates | 5 | 40.00% | 60.00% | 0.5601 | 40.00% | 60.00% | 0.5250 |
| Pooled, unique candidates | 18 | 50.00% | 77.78% | 0.6834 | 55.56% | 83.33% | 0.6829 |

Lexical scoring recovered the direct proof-use witness more often than the slot controls in these two fixed files. The pooled MRR gap almost disappears in the unique-candidate subset. One determinant bank has a BM25 witness-score tie handled fractionally. The earlier three-file source gate remains missed. With two conditional source files and no independent evaluation split, the result describes this diagnostic only. A direct witness establishes occurrence in one checked proof. This study leaves executable applicability and alternative proofs unmeasured.

Run `python3 -B verify_public.py` in this directory for the public count-only checks. Use Python 3.10 or newer to replay privately with the [sealed statement transport](../mathlib_premise_statement_transport/).

```sh
input=/path/to/sealed/private/statement-transport
work=/path/to/new/private/lexical-diagnostic
python3 -B produce.py --rows "$input/reader-statement-only-private.json" --work "$work"
python3 -B evaluate.py --labels "$input/scorer-sidecar-private.json" --work "$work" --out "$work/aggregate.json"
```

Generated rows, score vectors, declaration IDs and label sidecars stay out of the repository.
