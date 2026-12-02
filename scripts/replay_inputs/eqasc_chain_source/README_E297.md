# eQASC matched-chain source census

The frozen development gate failed. The authenticated author JSON contains 926 questions and 9,190 crowd-rated chains for their fixed correct answers. The detailed tags permit a comparison between `yes` (the facts combine) and `no` (the facts fail to combine). The census excludes 2,361 `?` annotations and the released one-fact, defective-answer and uncertain categories. The public file supplies one released categorical label per chain. Individual worker votes and preferred label under a finer adjudication cannot be recovered from this file. Author credit is due to Harsh Jhamtani and Peter Clark under the author release's CC BY 4.0 terms. [Author release and license](https://github.com/harsh19/Reasoning-Chains-MultihopQA) · [Author paper and annotation instructions](https://aclanthology.org/2020.emnlp-main.10/).

| Counted development scope | Matched pairs | Questions | Fact-connected components |
|---|---:|---:|---:|
| Same shared fact and original slot | 703 | — | — |
| Also exact token width at both slots and for both orders | 56 | — | — |
| Also same whole-answer-phrase occurrence at the replaced slot | 50 | 45 | 1 |
| Frozen complete-inventory graph after earlier-source exclusions | 0 | 0 | 0 |
| Narrow pair-display-only sensitivity after earlier-source exclusions | 39 | 36 | 35 |

All 926 development questions formed one transitive component in a graph that includes the published seed facts and all proposed choice-specific retrieval candidates. The only component had exact overlaps with both earlier sources. Across all eQASC candidate facts, 369 questions touched the scoped SciQ exact source and 164 touched OpenBookQA, including one identical normalized question stem. The question counts are not disjoint. The narrower explicitly displayed-pair-only sensitivity leaves three components with the second fact held fixed, below the required six. That sensitivity is not the primary registered independence graph. No other role or model was opened.

The source role is a publisher-annotated evidence-chain judgment. A correct original answer is fixed across each pair, and originally rated chain facts are kept verbatim. Rated pairs do not establish causal hop necessity or independent word knowledge. The eQASC release numbers choices `1`–`8` and places the original answer first for every development question. A future reader would see the exact candidate text with no option labels or earlier 8-choice context. The other 62,648 retrieved chains do not have author labels and only inform grouping. The aggregate includes a broader release-tag sensitivity with the additional categories, including no-majority/ambiguous tags. It is an ineligible permissive bound and should not be used as a benchmark result.

The exact SciQ source comparison uses all named original roles only for question and support identities, with whole passages plus a fixed punctuation/space segmentation. The OpenBookQA comparison reuses the pinned E270 projection of E252 publisher dev/test question stems and facts plus E264 reviewer clues. It does not account for every OpenBookQA training record. The two author projects describe different collection procedures, but QASC used OpenBookQA in training a distractor/adversary filter and derived its 17-million-fact base from web documents. SciQ used textbooks. eOBQA is directly built on OpenBookQA test questions and the same QASC fact corpus, while the 855 eQASC-perturbed chains are validity-preserving. Those releases are separate. Exact normalization does not establish independence from paraphrased material, common educational sources, or model pretraining. [QASC collection and adversary](https://arxiv.org/abs/1910.11473) · [SciQ original paper](https://aclanthology.org/W17-4413/) · [eQASC and its companion releases](https://aclanthology.org/2020.emnlp-main.10/).

## Replay

The author [data README](https://github.com/harsh19/Reasoning-Chains-MultihopQA/blob/master/data/README.md) links to a [public Drive folder](https://drive.google.com/drive/folders/1Mal9Xi4VA8LRCsmQSisF3D0_I_ir_WJm) with the [eQASC data subfolder](https://drive.google.com/drive/folders/1PLo7i6RmH25jm4ekTP2bAmgaIVSbEjL2). Use only the exact development member in `TRANSPORT_E297.safe.json`, for which the [independent ParlAI recipe](https://raw.githubusercontent.com/facebookresearch/ParlAI/main/parlai/tasks/eqasc/build.py) publishes the same SHA-256. Obtain the exact previously archived SciQ ZIP and regenerate the private OpenBookQA identity projection in authorized custody using the exact `openbookqa_projection_e270.py` carried here. That utility requires the prior KAM E267 source stage, E252 publisher archive and E264 receipts and reviewer files in authorized custody, plus `source_audit_e270.py` and `transport_e270.py` from KAM `scripts/replay_inputs/sciq_source_capacity/fidelity-stage`. The exact private projection already produced by the earlier E270 audit can also be used directly. All native replay commands authenticate the same whole projection hash. Obtain the existing pinned Llama tokenizer artifact. Keep all four inputs outside the replay package.

```sh
shasum -a 256 -c E297_SAFE.sha256
python3 -B fixture_e297.py
python3 -B audit_e297.py --protocol PROSPECTIVE_E297.md \
    --dev "$EQASC_DEV" --sciq "$SCIQ_ARCHIVE" --openbook "$OPENBOOK_PROJECTION" \
    --tokenizer "$LLAMA_TOKENIZER" --output reproduction.safe.json
cmp SOURCE_CENSUS_E297.safe.json reproduction.safe.json
python3 -B verify_independent_e297.py --dev "$EQASC_DEV" --sciq "$SCIQ_ARCHIVE" \
    --openbook "$OPENBOOK_PROJECTION" --tokenizer "$LLAMA_TOKENIZER" \
    --aggregate SOURCE_CENSUS_E297.safe.json
```

`audit_e297.py` requires `tokenizers==0.22.2` for the exact prompt widths. The generated fixture uses only the standard library. The independent native checker recomputes strict geometry by Cartesian search and replays dependency closure with a breadth-first traversal.
