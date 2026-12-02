# ROPES source feasibility for fixed-question context swaps

The fixed native context-swap study stopped at source qualification. The exact author archive contains 10,924 training questions across 1,412 source paragraphs and 1,688 development questions across 203 paragraphs. Every development question has one original nonempty answer. The archive carries a single enclosing collection title per role and no usable per-passage citing article, worker or source document identifier. This study scoped exact source independence to released text, question and context identities. [Ai2 dataset card](https://huggingface.co/datasets/allenai/ropes) · [Original method and metrics](https://aclanthology.org/D19-5808/).

| Source qualification | Fixed background, varied situation | Fixed situation, varied background |
|---|---:|---:|
| Exact same question and differing variable field | 291 | 0 |
| Also opposite original gold answers | 46 pairs across 5 components | 0 |
| Above after train and scoped earlier-source exclusions | 8 pairs across 2 components | 0 |
| Also stable, unique and aligned answer echoes | 0 | 0 |
| Complete exact token-shape pairs | 0 | 0 |

The 46 literal opposite-gold pairs span 74 distinct questions and share only five independent exact source components. The clean cases span 15 questions, with one calibration component and one future assessment component before the echo gate. No case reached the registered matched-token stage. The strict source floors were 24 calibration and 72 assessment components in either lane.

The combined background/situation/question graph has 51 development components; 42 touch publisher training. Exactly 66 development rows hit an archived SciQ context sentence, including 56 complete-context matches. These rows touch 11 source components. The pinned OpenBookQA and eQASC projections had zero exact matches within their scoped inventories. Safe exact exclusions leave 447 dev questions across seven components. A context-only sensitivity gives the same 447 rows and seven components. These are exact normalized matches to cached named sources. Paraphrases, the complete earlier Wikipedia corpus, pretraining, topics and writer identity stay outside that measured scope. Author original archive metadata lists separate train and dev only. All 10,924 train answers were removed at the byte-frame projection before JSON decoding, and no publisher ROPES test member or model output was opened.

The official development benchmark still supports ordinary answer exact match and word-level F1. An unfiltered full-dev score would describe the author's published development population. The 447-row restricted scope could be reported alongside it as a sensitivity. A claim of independently held scientific context reversals would require another corpus or a different treatment. The [separate authored-question design sketch](ALTERNATE_E311_DESIGN.md) records that option and the hard seven-component ceiling for reuse of this release. [Ai2 metrics](https://huggingface.co/datasets/allenai/ropes/blob/main/README.md).

## Replay and source credit

The single cached byte-identical release is the 3,395,072-byte author train/dev archive, exact SHA-256 `ba26329832f84d8c2660de1120a1d7ff086cdf8580eabeebd721c092020763e2`. Credit Kevin Lin, Oyvind Tafjord, Peter Clark and Matt Gardner. The author release is licensed CC BY 4.0. The raw archive, earlier-source comparators and registered Llama tokenizer remain outside this public-safe code/aggregate package. [Author download pin](https://huggingface.co/datasets/allenai/ropes/blame/79fd48cb2a507e5e9e597d9043a294d16fc5a337/dataset_infos.json) · [Source registry and citation](https://registry.opendata.aws/allenai-ropes/) · [License](https://creativecommons.org/licenses/by/4.0/).

Use Python 3.11 with `tokenizers==0.22.2` for the native projection. The commands require the exact earlier original SciQ publisher archive, the scoped OpenBookQA projection independently prepared for E270, and the original E297 eQASC development JSON. There are no public text items, IDs, choices, labels or per-case outputs in the aggregate.

```sh
shasum -a 256 -c E311_SAFE.sha256
python3.11 -B fixture_e311.py
python3.11 -B audit_e311.py --protocol PROSPECTIVE_E311.md \
  --archive "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" --openbook "$OPENBOOK_PROJECTION" \
  --eqasc "$EQASC_DEV" --tokenizer "$LLAMA_TOKENIZER" --output reproduction.safe.json
cmp SOURCE_CENSUS_E311.safe.json reproduction.safe.json
python3.11 -B verify_e311.py --aggregate SOURCE_CENSUS_E311.safe.json \
  --archive "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" --openbook "$OPENBOOK_PROJECTION" \
  --eqasc "$EQASC_DEV" --tokenizer "$LLAMA_TOKENIZER"
```
