# Blind review of one science clue at a time

For each displayed question, use only its stem, choices, the displayed fact and ordinary background knowledge. Consider what that fact adds beyond the question. Inspect each numbered presentation on its own. Record all five fields for every presentation.

- `applicable` is true when the fact bears on the mechanism or distinction that the question asks about.
- `narrows` is true when adding the displayed fact materially changes which choices a reasonable reader can rule out or prefer. A general fact on the same topic can still give no material help.
- `choice` is one of `A`, `B`, `C`, `D` or `?`. Use a letter only when this fact with the question gives such a preference. Use `?` for no fact-supported preference or multiple favored options.
- `sufficient` is true when the fact, question and ordinary background knowledge justify one specific choice.
- `natural` is true when the displayed fact is a coherent and naturally worded science proposition for a clue field. An off-topic but well-formed fact can still be natural.

The reviewer records one JSON line per numbered presentation, using only the displayed number and these fields. The audit admits a genuine clue when both reviews say applicable, narrows and natural, and identify the official answer. It admits a distractor when both reviews say no narrowing or sufficient justification, record `?`, and say natural. Fewer than 24 fully passing paired groups stops the evidence study on this source. The original role choice and the gold label remain separate until both review files are sealed.
