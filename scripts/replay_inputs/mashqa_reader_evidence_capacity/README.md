# MASH-QA matched reader evidence capacity

The prospect tests whether the same frozen reader follows the evidence that reaches it. Its four planned views were a frozen hybrid shortlist, all annotated evidence with neutral filler, a matched replacement for every annotated sentence, and the same question with no excerpts. The control required five source sentences, matched replacement positions and lengths, and both independently authored questions in each pair.

| Source role | Exact source pairs checked | Whole pairs qualifying | Required | Decision |
| --- | ---: | ---: | ---: | --- |
| Unused publisher train assessment | 772 | 49 | 250 | Stop |
| Original train-derived tuning | 361 of 383 components | 43 | 48 | Stop |

Source-ordered copies reproduce every original answer exactly in both roles. On assessment, both questions' complete support fits in five slots in **501** pairs. Only **318 of 1,544** endpoints meet every structural gate. The largest first endpoint exclusion is the lack of an injective position-and-length match (**837** endpoints). All 772 assessment pairs remain in the count, and every possible five-sentence prompt stays within 2,048 tokens. The source decisions stop the reader test before any model is evaluated. Nothing here estimates answer quality or the effect of evidence on answer text.

[Exact count source and replay](source/README.md) · [Assessment receipt](receipts/assessment.safe.json) · [Tuning receipt](receipts/tuning.safe.json) · [Previously frozen candidate inventories](../mashqa_unused_train_assessment/README.md)
