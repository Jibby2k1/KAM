# Generated English voice and role geometry

This generated source qualifies directed role questions on simple transitive entries. Every abstract event has active and explicit `by` passive renderings with identical role truth and opposite mention order. Each presentation asks for either the actor or the other participant and uses both candidate layouts. The person names are invented and of the same type. An exact entry key resolves the intended event even when other records use the same verb and names.

| Split | Source units | Reader presentations | Verb lemmas | Name tokens | Outer templates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 96 | 3,072 | 8 | 16 | 3 |
| Development | 32 | 1,024 | 4 | 12 | 2 |
| Transfer | 48 | 1,536 | 6 | 12 | 2 |
| **Total** | **176** | **5,632** | **18** | **40** | **7** |

Each source unit has 32 crossed presentations. Short and long contexts contain two and eight filler entries. Neutral fillers use unrelated names under the same frame and predicate. Conflicting fillers use the original two names with reversed roles and different event keys. Noise variants preserve whitespace word count for the matched length and voice. Context averages 36–37.5 words in the short condition and 108–112.5 in the long condition. The target entry varies among three positions and the long version extends the same two short filler identities. The transfer split changes names, verb forms and outer templates together while retaining the basic voice grammar.

An exact parser with no generator imports independently recovered all 5,632 labels from reader text and choices. It confirmed balanced answer slots, direct and mirrored role complement, event identity and scope, and full separation of the declared name, lemma, verb-form and outer-frame vocabularies across splits. It rejected four wrong-label, role-swap, missing-key and duplicate-key controls. Fresh generation and verification matched the published manifests byte for byte. This is data and geometry qualification for a constrained compositional grammar. It uses no natural annotation and includes no model fitting or scoring.

## Replay and formats

Use Python 3.9 or newer and the standard library. The fixed roster, verb forms, grammar and seeds were committed before generation. The separately produced reader and truth files share an opaque row key. A reader row contains `id`, `question`, `context`, and `choices`. Truth records contain the `correct_slot` and fields for paired aggregation. Preserve the split and truth boundaries for any subsequent scoring protocol.

```sh
python -B verify.py --self-test
python -B build.py fixture
python -B verify.py --input fixture --out replay-aggregate.json
cmp fixture-manifest.json fixture/manifest.json
cmp aggregate.json replay-aggregate.json
```

`fixture-manifest.json` SHA-256 `c72f41291106d881e694a28e91968d1c37106283b36e305e4aa27581ed3b3cfc`. `aggregate.json` SHA-256 `42ccd7926afde8f332af0eee4a4419a837b646a23303ce7c650fa849af2478fd`.
