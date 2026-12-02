# SciQ complete-support source qualification

E287 searched for a new development-only SciQ panel with complete publisher paragraphs. The previous one-sentence study, E286, had passed structural matching but reached only 4 of 48 jointly accepted pairs under blind semantic review. E287 reserved all those 48 validation components and their 48 training donor components. Exact earlier clue text was excluded wherever it recurred inside a new passage.

**Four validation components matched four separate training donors, below the registered minimum of 48.** The native source run exited normally with a recorded structural stop. Review packets were never created. Neither source choice labels, model outputs, nor external compute were used in E287.

| Validation field or outcome | Count |
|---|---:|
| Official validation questions | 1,000 |
| Earlier reserved target component | 48 |
| Empty normalized paragraph | 113 |
| Nonunique normalized options | 3 |
| Full normalized option occurs in source support | 770 |
| No shared question content word | 10 |
| Passed source screen, with no fully matched donor | 52 |
| Passed source screen and matched at least one donor | 4 |

Counts use ordered exclusion. The option-echo row counts occurrences of any displayed choice, regardless of its correctness. It measures the failure of this specific answer-echo-free prompt construction. The study used author-provided, verbatim complete support fields and never shortened or edited them. The donor census retained 5,015 complete support units in 4,980 distinct training components. Of 1,508 passage edges with matched positive question overlap, eight met all registered conditions, giving a maximum matching of four.

The no-passage baseline remains specified in the prospective protocol using the same question and A–D blocks. No related model or semantic effect was estimated. E286's separate failure stays unchanged. E287 does not qualify test inputs or benchmark held model accuracy.

## Reproduction

Use Python 3.11 and verify `E287_STAGE.sha256` and `E287_CHECKER.sha256` with `shasum -a 256 -c`. Run the aggregate-only replay below with a fresh output. It requires no originals, options, answers, or locally protected files.

```sh
python3 -B verify_capacity_e287.py \
  --capacity capacity-safe.json \
  --capacity-sha256 72c83415776b59186d174208d4bd702c74ec76e64329df7541787cda504c5992 \
  --output replay-verification.json
cmp replay-verification.json capacity-verification-safe.json
```

The generated terminal tests can be replayed with `python3 -B fixture_terminal_e287.py`. Two additional generated fixtures use tokenizers 0.22.2 and the pinned Llama tokenizer identified in `e270/SOURCE_LOCK_E270.json`. Run `fixture_geometry_e287.py` and `fixture_matching_e287.py` with `--tokenizer PATH_TO_TOKENIZER_JSON`. The first checks exact agreement of the two geometry predicates over 400 generated complete-paragraph comparisons and adversarial answer-append and whitespace cases. The second verifies a three-row matching fixture, including previous reservations and cross-line literal-choice rejection.

The full requalification command is defined by `prepare_e287.py --help` and hardcoded exact custody receipts. Native replay requires the original published SciQ archive, the scoped OpenBookQA digest projection and the previous SciQ option and component custody artifacts, with each publisher's applicable permission and terms. These archives, native sample elements, author answers, validation proof labels, review items, and individual submissions are absent from this package. The official test question/support archive geometry contributes only exact cross-role exclusion keys. No official test options, answers, reader/scorer roles, or packets were opened. [Ai2 SciQ dataset](https://allenai.org/data/sciq) · [Author paper](https://aclanthology.org/W17-4413/)
