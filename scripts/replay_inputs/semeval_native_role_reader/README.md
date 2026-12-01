# SemEval directed relation reader panel

The exact 48 source-qualified opposite-direction pairs support 96 original training sentences, four presentations per sentence, and 384 presentations per evidence view. A reader sees the supplied relation and its lexicalized role question, two marked spans, and their A/B mapping. The independent geometry verifier found both complementary roles, both layouts and equal gold-slot frequencies in every source.

The literal view preserves the original sentence exactly after removing the two source annotation tag pairs. The masked view replaces only the two annotated noun spans with identical placeholders. The mentions-only view keeps both original phrases in textual order and removes all surrounding context. Only the evidence line differs across views. Five of the 96 masked sentences repeat an exact normalized marked noun phrase outside its span, including three Component–Whole and two Instrument–Agency sources. This is a span-masking control. Authority for direction comes from the organizer labels and corresponding relation-definition files. The four relation families use separate observed lexical components, with document IDs unavailable. This admission receipt contains no model performance.

The three evidence views share the same pair, source and presentation ordering, with their A/B alignment verified independently from prompt text. The reader and grade files are physically separate. A raw uppercase A-versus-B logit difference can be multiplied by alignment to point toward the first lexical role at the earlier mention. The independent truth sidecar gives only that orientation sign. The README, code and receipt omit source inputs, rendered prompts, row IDs and grade labels.

Replay with Python 3.11 and NetworkX 3.6.1. `ARCHIVE`, `CAPACITY_CODE`, and `CAPACITY_RECEIPT` refer to the source-locked archive and the published capacity code and receipt. The scratch directory is private. A replay with a different Python hash seed produced byte-identical reader files and count-only receipt.

```sh
python -B materialize.py --fixture
python -B materialize.py --archive "$ARCHIVE" --capacity-code "$CAPACITY_CODE" \
  --source-receipt "$CAPACITY_RECEIPT" --out local-private-panel
cmp reader-receipt.json local-private-panel/reader-receipt.json
python -B verify_reader.py --panel local-private-panel
```

The original source paper and organizer release govern the resulting research use, with CC BY 3.0 Unported terms. The prompts retain the original article words aside from the stated controlled evidence changes and explicit prompt framing. [Task paper](https://aclanthology.org/S10-1006/) · [Organizer release](https://groups.google.com/g/semeval-2010-multi-way-classification-of-semantic-relations/c/7qlDLwIIcWI) · [License](https://creativecommons.org/licenses/by/3.0/)
