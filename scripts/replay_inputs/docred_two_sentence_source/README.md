# DocRED two-sentence source audit

The three-family structural gate required at least four globally disjoint
opposite-order pairs in each family. Organization control had exactly one
eligible pair after source and antecedent exclusions. The gate failed.

| Eligibility | Kinship | Geographic containment | Organization control |
| --- | ---: | ---: | ---: |
| Exactly two nominated evidence sentences | 13 | 38 | 1 |
| Adjacent nominated sentences | 6 | 12 | 1 |
| Endpoint mentions split across both sentences | 12 | 19 | 1 |
| Split endpoints and adjacent sentences | 5 | 8 | 0 |
| Equal first-anchor token widths | 7 | 11 | 0 |

The primary constructive counts are 13, 38 and 1, with certified cardinality
upper bounds of 17, 43 and 1. Within each relation, every pair has one
publisher-positive row in each physical order of the first complete endpoint
mentions. The selected rows are globally disjoint by normalized article,
full document, all endpoint aliases and known linked IDs, both constituent
witness sentences and the joint witness fingerprint. Both endpoint clusters
must have the same registered entity type. Each diagnostic was packed
independently.

Of 251 organization annotations with two distinct endpoints of the expected
type and no separately annotated reverse, 86 nominated exactly two sentences.
Whole-span geometry admitted 51. Exact overlap screening left 14 after FewRel
and seven after removing overlaps with the 104 witnesses from the first
DocRED census. These seven witnesses split into three head-first and four
head-later rows. The only constructible pair is for P127, owned by.

| Organization relation | Head first | Head later | Constructed pairs |
| --- | ---: | ---: | ---: |
| P112, founded by | 0 | 0 | 0 |
| P127, owned by | 2 | 3 | 1 |
| P355, subsidiary | 0 | 1 | 0 |
| P749, parent organization | 1 | 0 | 0 |

The earliest complete annotated mention defines each endpoint's physical
order. A split case has one registered endpoint per sentence and no advance
finding about whether the two sentences establish the role. In the primary
eligible set, 69 of 80 kinship witnesses, 149 of 176 geographic witnesses,
and five of seven organization witnesses meet this split criterion.
There was no semantic witness review for this audit. The first DocRED
single-sentence suitability decision remains a distinct result.

The census read the existing exact 3,053-document annotated training cache.
The author payload and revision-pinned mirror were checked for byte
equality after expansion and matched the first census receipts. The original
FewRel training overlap screen used the already cached 44,800-row training
split. No acquisition, model scoring, or evaluation-split access occurred.
This package includes aggregate counts and replay code. Raw witness text,
titles, aliases, individual fingerprints, rosters, and blind packets are
outside this package.

The source publisher provides the DocRED release and its repository license.
Underlying Wikipedia text is governed by the applicable Wikimedia reuse
terms. Sources for the training release are documented in the verified
antecedent protocol. [DocRED paper](https://aclanthology.org/P19-1074/) ·
[Publisher data instructions](https://github.com/thunlp/DocRED/blob/master/data/README.md) ·
[Repository license](https://raw.githubusercontent.com/thunlp/DocRED/master/LICENSE) ·
[Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

Use the locked first census directory and original FewRel training file to
reproduce these counts with Python 3.8 or later. The command opens no network
connection and requires a fresh output path. Two local replays were
byte-identical.

~~~sh
python3 -B census.py --antecedent LOCKED_FIRST_CENSUS --fixture
python3 -B census.py --antecedent LOCKED_FIRST_CENSUS \
  --fewrel-training LOCKED_FEWREL_TRAINING_FILE --output NEW_COUNTS.json
shasum -a 256 -c MANIFEST.sha256
~~~
