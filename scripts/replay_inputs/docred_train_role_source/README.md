# DocRED training source census for directed same-type roles

The locked census found 52 globally disjoint opposite-order pairs, covering
104 author-annotated single-sentence witnesses. Kinship contributed 24 pairs,
geographic containment 24, and organization control 4. The corresponding
source-cardinality upper bounds were 25, 47, and 5. Every selected endpoint
had the same publisher-assigned NER type as the other endpoint in its witness.

| Family | Endpoint types | Constructed pairs | Pair upper bound | Equal-width pairs | Equal-width upper bound |
| --- | --- | ---: | ---: | ---: | ---: |
| Kinship | PER / PER | 24 | 25 | 13 | 27 |
| Geographic containment | LOC / LOC | 24 | 47 | 11 | 23 |
| Organization control | ORG / ORG | 4 | 5 | 0 | 0 |

The upper bounds for the stricter width-matched pass are simple sums of
property bounds and can be looser than the family bounds in the main pass.
All 104 head-role rows are balanced by physical endpoint order within
property. A constant physical side succeeds on 52/104 rows and on neither
direction jointly in any of the 52 opposite-order pairs. Equal endpoint
types give a type-only choice no information within a row. Publisher
annotations mark evidence sentence indices. Independent review of whether
each sentence establishes the directed claim is a separate phase. Unlabeled
reverse directions were not counted as negative relation facts.

The source authors link a public Google Drive folder containing the separate
annotated training JSON. The same author namespace offers an MIT dataset
card and a pinned, separately downloadable training gzip. The direct JSON
and pinned gzip expanded byte for byte identically, including the glossary.
Only these two exact payloads and their two checks were acquired. The
publisher license for the annotation release and reuse terms for underlying
Wikipedia text are documented separately. Any later sharing of text would
require the corresponding article attribution and applicable terms. This
package contains no article text or row-level artifacts.
[DocRED paper](https://aclanthology.org/P19-1074/) ·
[Author data instructions](https://github.com/thunlp/DocRED/blob/master/data/README.md) ·
[Repository license](https://raw.githubusercontent.com/thunlp/DocRED/master/LICENSE) ·
[Pinned dataset card](https://huggingface.co/datasets/thunlp/docred/blob/7985b4e0371e6c61a756feb41b7b27becf71c666/README.md) ·
[Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

Exact source screening covered all 44,800 accessible FewRel training rows,
including known endpoint IDs, normalized aliases and sentence fingerprints.
DocRED records have article-local entity indices and contained no explicit
linked item IDs in the checked fields. Scope of cross-corpus exclusion is
therefore exact visible aliases and exact normalized sentence text. The
study did not resolve latent aliases, paraphrased overlap, or pretraining
exposure. Neither official development nor test content was opened.
[FewRel release](https://thunlp.github.io/1/fewrel1.html)

Re-DocRED reannotated the same 3,053 training documents, supplementing human
labels and logical closure. Its two held-out splits derive from the original
development articles. It could support a different annotation sensitivity
question, while this census requires a source distinct from FewRel. Revised
payloads were outside the acquisition scope.
[Re-DocRED paper, Sections 3.1–3.2](https://aclanthology.org/2022.emnlp-main.580/)

Run the published-count audit with Python 3.10 or later. Exact source replay
also requires the original bounded local source cache and verified FewRel
train split. The shell invocation lets an authorized reproducer supply those
paths, and performs no network retrieval itself.

~~~sh
python3 verify_aggregate.py
python3 census.py --fixture
python3 census.py --source LOCKED_SOURCE --fewrel-training LOCKED_FEWREL_TRAIN --output NEW_AGGREGATE.json
~~~
