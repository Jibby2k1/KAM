# Blind review of a single SciQ clue

Use only the displayed question, four displayed choices, one displayed clue, and ordinary background knowledge. Judge each numbered presentation on its own. Some presentations may share a question. Keep judgments separate and do not use anything shown in another presentation. Use no external source and do not infer which condition a record belongs to.

Record these fields for every presentation.

- `related` is true when the clue concerns the science topic, mechanism, or distinction in the question. A related clue can provide no useful evidence.
- `necessary` is true when the clue supplies a material inferential premise specific to the distinction the question asks about and the other displayed text does not itself supply that premise. An expert may already know the fact. A clue can narrow choices without resolving the question.
- `sufficient` is true when the clue, the question, and ordinary background knowledge justify exactly one of the displayed options. Do not mark true merely because you can solve the question from memory without using the clue.
- `choice` is one of `A`, `B`, `C`, `D`, or `?`. Give a letter only if the clue materially favors exactly one option even if uncertainty remains. Use `?` for no clue-supported preference or for multiple favored options.
- `natural` is true when the clue is a coherent, naturally worded proposition usable on its own, with no broken reference, fragment, or hidden dependence on external text.
- `leakage` is true when a direct answer echo, formatting cue, or incidental wording gives away an option without the purported scientific inference. Normal references to scientific concepts are allowed.
- `uncertain` is true if you cannot confidently settle any required judgment. Count uncertainty conservatively. It is appropriate to say that a clue is insufficient and still have high confidence in that judgment.

Write one JSON object per numbered presentation with exactly these seven judgment keys and the integer `number`. Keep booleans as JSON booleans. Example formatting only: `{"number":1,"related":true,"necessary":false,"sufficient":false,"choice":"?","natural":true,"leakage":false,"uncertain":false}`.

Keep source text, clues, choices, and item-level judgments local. Report only the number adjudicated and the exact file digest. A reviewer sees no condition identity or expected answer.
