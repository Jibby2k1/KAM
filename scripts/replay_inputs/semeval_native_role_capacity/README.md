# SemEval-2010 directional relation source qualification

All four fixed families passed the capacity gate of 12 matched opposite-direction pairs. Each frozen pair uses two independently selected source components. The 48 frozen pairs use 96 distinct components across all four families.

| Relation family | Original rows | Rows retained after family coalescing | Exact maximum pairs | Frozen pairs |
| --- | ---: | ---: | ---: | ---: |
| Cause–Effect | 847 | 154 | 45 | 12 |
| Instrument–Agency | 419 | 112 | 12 | 12 |
| Component–Whole | 870 | 171 | 52 | 12 |
| Message–Topic | 629 | 107 | 22 | 12 |

The four families contributed 2,765 rows after excluding the 891 training examples reused from SemEval-2007 and all other relations. Exact shared marked terms, duplicate sentences, and masked near-duplicates coalesced into 439 components. Excluding all 33 components that crossed a relation label removed 2,221 rows, with 2,114 in the largest component. Matching controls the unordered endpoint length bins and between-span distance bin. The source lacks original document IDs; these are disjoint components under observable lexical and duplicate criteria. The results establish source geometry. No reader was fit or scored.

The acquisition checked the public mirror at commit `3ed01ed5cec6731f631b83f3ab5cd3c8532f7e68`, with 1,964,087 bytes and SHA-256 `3bfd3ed634d844c9f95d1e4a1bb042b1c6d498ed7b4182dcadecde9bb95a8e71`. The exact enclosed training release notice confirms v1.0 and CC BY 3.0 Unported, consistent with the organizer announcement. Only the original 1,397,759-byte training member and its release notice were opened. All 8,000 original training IDs and two marked character spans per row were verified. Official test contents and answer keys were unopened. This release contains only analysis code, protocol, counts, and commitments.

Replay with Python 3.11 and NetworkX 3.6.1. `ARCHIVE` refers to the independently downloaded pinned mirror ZIP. A second run with a different Python hash seed reproduced the original count-only receipt byte for byte. The independent checker exhaustively enumerates masked near-duplicates and matches the exact maximum with a binary program, using NumPy and SciPy 1.17.1.

```sh
python -B capacity.py --fixture
python -B capacity.py --archive "$ARCHIVE" --out new-aggregate.json
cmp aggregate.json new-aggregate.json
python -B verify_capacity.py --archive "$ARCHIVE" --aggregate aggregate.json
```

- [Hendrickx and colleagues' original source and task paper](https://aclanthology.org/S10-1006/)
- [Organizer's dated release notice](https://groups.google.com/g/semeval-2010-multi-way-classification-of-semantic-relations/c/7qlDLwIIcWI)
- [Dataset license](https://creativecommons.org/licenses/by/3.0/)
- [Pinned archive locator](https://github.com/JoelNiklaus/SemEval2010Task8/commit/3ed01ed5cec6731f631b83f3ab5cd3c8532f7e68)
