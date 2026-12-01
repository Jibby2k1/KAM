# GUM cross-voice syntactic role source qualification

The frozen English source panel did not meet the 12-pair gate. The 59 author training documents have 59 explicit unique document IDs and distinct exact text fingerprints. Their 2,881 sentences yielded 935 active and 47 explicit `by` passive candidates after the basic and span checks. All 47 prior eRST source document IDs were excluded through the genre lock. GUM remains the common publisher. The three original non-training document bodies stayed sealed.

| Fixed matching scope | Distinct lemma upper bound before global collisions | Exact maximum pairs | Distinct source documents |
| --- | ---: | ---: | ---: |
| Same genre, mixed endpoint types | 13 | 8 | 16 |
| Pooled genres, mixed endpoint types | 24 | 11 | 22 |
| Same genre, no pronouns | 6 | 3 | 6 |
| Same genre, no pronouns, identical endpoint type | 2 | 1 | 2 |

All four 12-pair formulations were infeasible under global document, matched verb lemma, sentence, and endpoint wording constraints. The eight matched primary pairs span all four source genres. The no-pronoun same-type result admits one pair in news. This source ceiling describes admitted annotations and geometry. It provides no candidate reader results or evidence of learned transfer.

The author annotations identify two aligned grammatical slots with `nsubj` and `obj` in active clauses, and `obl:agent` with a direct `case=by` word and `nsubj:pass` in passive clauses. This is normalized syntactic role evidence. A verb can have different lexical senses or map those syntactic slots to different real-world participants. The core nominal closure and anchor-clause window use exact CoNLL-U basic token geometry. Matching does not treat each line as an independent editor or publication. The original 25 additional essay and fiction objects with noncommercial source licenses stayed unopened. [Native GUM dependency and source format](https://gucorpling.org/gum/build.html), [corpus annotation and text licenses](https://github.com/amir-zeldes/gum/blob/1d999e5a0327ecb83015007774f6a9be23ecbc41/LICENSE.md), [UD passive subject](https://universaldependencies.org/en/dep/nsubj-pass.html), [UD passive agent](https://universaldependencies.org/en/dep/obl-agent.html).

## Reproduce

Use Python 3.11 with NumPy 2.4.6 and SciPy 1.17.1. Author dependencies are individually pinned by object bytes and Git blob hash. Keep the native training files outside the public tree.

```sh
python -B fetch_pinned_train.py lock private
python -B fetch_pinned_train.py fetch private
python -B audit.py --self-test
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B audit.py --private private --out private/replay.json
cmp aggregate.json private/replay.json
```

The fresh replay matched `aggregate.json` byte for byte. Its SHA-256 is `658f9b11903ba96fbf5354c66b8c97cfe2bc4d40d8065c3f2b26a078f215e574`.
