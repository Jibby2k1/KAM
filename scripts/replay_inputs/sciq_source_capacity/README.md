# SciQ local standard roles and natural-clue geometry

E270 uses the exact original Ai2 SciQ archive under CC BY-NC 3.0. The full official validation and test roles each retain 1,000 questions for the question-plus-choices comparison without supplied support. The reader adapter places the correct option in each slot 250 times per role. Validation has two exactly duplicate displays and three after text normalization. Test has nine under either rule. All remain in the conventional denominator. These are source and option-geometry counts. Accuracy awaits a model evaluation. [Ai2 SciQ dataset](https://allenai.org/data/sciq) · [Author publication](https://aclanthology.org/W17-4413/) · [License legal code](https://creativecommons.org/licenses/by-nc/3.0/legalcode).

The initial answer-free SciQ receipt is preserved alongside the later scoped OpenBookQA projection receipt. The later source scope uses official OpenBookQA development and test questions and assigned facts plus all E264 reviewed clues. SciQ test has one direct exact fact overlap and zero direct exact stem overlaps. The test role stays complete for the conventional benchmark. Reserving that shared component leaves 998 exact-clean test components for independent evidence construction. Validation has no detected exact stem or fact intersection with this scope. These are all exact normalized observed alignments.

The reviewed option adapter processed only native validation and test author answers in local custody, with distinct reader and scorer outputs. The evidence script has only the anonymous option arrays and previously bound question/support authority. The evidence rule rejects any literal full normalized choice phrase in an origin or donor, requires positive matched question overlap, the same four per-choice lexical overlap counts, exact token width and unchanged outside-clue geometry, and unique disjoint original train donor components. These rules establish mechanical matches. Semantic support, donor irrelevance and phrasing still require a separate blind review. This stage used zero models and transfers.

The original matcher and an independent exact early-rejection replay both produce the same byte-identical aggregate. They qualify **463 validation** and **482 test** components with distinct donor components. The required floors are **48** and **96**. This is a structural pass. True clue sufficiency and the natural donor's irrelevance to all options are the next separately blinded development check.

Replay the public aggregate checks with:

```sh
python3 -B verify_safe_e270.py --evidence-sha256 213a07c5296bf55d912952c5b1d8790dfe9e2a118b26832b3649bdd19f2ac337
```

[Original source protocol](PROTOCOL_E270.md) · [Structural aggregate](evidence-structure-safe.json) · [Independent output](verification-safe.json) · [Checksums](SHA256SUMS)
