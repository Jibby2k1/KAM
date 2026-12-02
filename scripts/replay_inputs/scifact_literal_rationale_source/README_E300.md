# SciFact source separation and literal rationale substitution

The original development set is suitable for reporting standard labeled metrics as a historical development benchmark. A stricter literal-replacement study stopped at the source gate. All 300 development claims were already evaluated by KAM's earlier SciFact full-corpus study. A related study used equal-token-count masking of rationale unions on 182 claims. This audit addresses literal whole-sentence replacement and the publisher train/development document boundary. No new inference or test-run outcomes were read.

| Original development scope | Claims | Supports | Contradicts | No information | Exact components |
|---|---:|---:|---:|---:|---:|
| All publisher development | 300 | 124 | 64 | 112 | 247 |
| No connection to publisher training under registered identities | 104 | 47 | 17 | 40 | 83 |

196 development claims share at least one original cited abstract ID with publisher train. The two exact normalized claim matches occur among these cases. Normalized title and whole-abstract identity identify the same 196 claims. Adding shared normalized abstract sentences of eight or more words did not change the boundary. Exact connected components control these observed identities. The original release lacks the citing-article ID and individual annotator votes, and broader topic and pretraining independence remain unverified. The benchmark's citation-derived claims cover basic and clinical scientific literature. Some refuting claims were created by expert negation. The authors performed an independent reannotation quality check, with stance κ 0.75 and rationale-sentence κ 0.71, on 232 claim-abstract annotations. [Author paper](https://aclanthology.org/2020.emnlp-main.609/).

The 338 published evidence sets comprise 313 one-sentence, 22 two-sentence and three three-sentence sets. There are 122 claim-abstract units with exactly one original rationale of one or two sentences. Of these, 103 are the sole recorded rationale for the entire claim. There are 11 single-set two-sentence units, including three noncontiguous sets. Retaining only a proper subset of a marked rationale does not itself establish a scientific `NOINFO` verdict. An in-abstract unmarked sentence is a candidate control. The corpus also contains a distinct source contrast of 130 cited claim-abstract pairs with no annotated evidence for that claim, with annotation at the whole-abstract level.

| Geometry | All development claim-abstract units | Connected train-clean units |
|---|---:|---:|
| Single author rationale with one or two sentences | 122 | — |
| Equal-width rationale member and unmarked control slot | 15 | 5 |
| Also at most two original sentence ordinals apart | 9 | 4 |
| Same natural donor supports exact matched replacement at both slots | 0 | 0 |

The train-clean scope has zero equal-width units with a two-sentence original rationale. The exact literal replacement threshold required 24 components, including eight per stance and six with two-sentence rationales. The same common donor is mandatory in both substitutions and its original slot is withheld in the shared context. Stock Llama tokenization joins punctuation and the terminal newline at 672 of 673 examined slots. The exact slot alignment includes that unchanged delimiter in the boundary token while checking both complete outside-token segments and all retained slot bounds. Independent character-coordinate and graph checks reproduce the counts.

## Evidence and metric lanes

The lowest-cost way to fill the standard scorecard gap is to report the paper's four separate precision, recall and F1 rows on the full historical 300-claim development set under a genuinely blind sentence-selection design. Abstract label-only and abstract label-plus-rationale are separate. Sentence selection and sentence-plus-label are separate. The strict abstract scorer checks membership of at least one complete gold sentence set in the top three output sentences. Existing stance-only scores do not supply that measurement, and the official test gold stays closed. [Original evaluation](https://github.com/allenai/scifact/blob/master/doc/evaluation.md) · [Paper reference tables](https://aclanthology.org/2020.emnlp-main.609/).

SciFact-Open is a possible **new abstract** transfer lane conditional on authenticated release custody and exclusions against the entire earlier corpus. Its original claim lineage is reused. New pooled abstract veracity labels have human adjudication, while their published sentence highlights are model predictions. The extension cannot give independently human-validated new rationale sentences, a fresh-claim test, or an equivalent exact pair under the E300 protocol. Its source-document metadata could be used to tighten origin grouping on linked claims where appropriate. [SciFact-Open source and annotation provenance](https://github.com/dwadden/scifact-open/blob/main/doc/data.md).

CLIMATE-FEVER offers a distinct actual claim population and five micro-judged evidence snippets per claim, with individual votes and Wikipedia article IDs. Its author dataset card currently lists an unknown dataset license. The author release and university page provide source and citation instructions but no verified grant for the entire annotated distribution. This metadata scout stops before acquiring records. [University release](https://www.sustainablefinance.uzh.ch/en/research/climate-fever.html) · [Author dataset repository](https://github.com/tdiggelm/climate-fever-dataset) · [Author dataset card](https://huggingface.co/datasets/tdiggelm/climate_fever).

## Replay

Reuse the exact 3,115,079-byte publisher archive from the original KAM SciFact run and the registered Llama `tokenizer.json`. The official archive and three exact publisher member SHA-256 commitments appear in `SOURCE_CENSUS_E300.safe.json`. Claims and annotations are CC BY 4.0; the abstract corpus carries the original authors' ODC-By 1.0 attribution. Credit Wadden, Lin, Lo, Wang, van Zuylen, Cohan and Hajishirzi and the S2ORC publishers. [SciFact release data licenses](https://github.com/allenai/scifact/blob/master/LICENSE.md).

```sh
shasum -a 256 -c E300_SAFE.sha256
python3 -B fixture_e300.py
python3 -B audit_e300.py --archive "$SCIFACT_ARCHIVE" --tokenizer "$LLAMA_TOKENIZER" \
    --protocol PROSPECTIVE_E300.md --output reproduction.safe.json
cmp SOURCE_CENSUS_E300.safe.json reproduction.safe.json
python3 -B verify_e300.py --archive "$SCIFACT_ARCHIVE" --tokenizer "$LLAMA_TOKENIZER" \
    --aggregate SOURCE_CENSUS_E300.safe.json
```

Native replay uses `tokenizers==0.22.2`. Only the publisher corpus and named train/development members are decoded. Native text, claim and document IDs, test members and per-row outputs are outside the public-safe package.
