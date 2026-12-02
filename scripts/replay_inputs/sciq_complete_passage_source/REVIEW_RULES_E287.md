# Independent review of one complete science passage

Use only the question, four choices, one displayed passage and ordinary background knowledge. Judge each presentation by itself, even if you see a question again. Do not use another presentation or external sources.

Record these fields for every numbered presentation.

- `related` is true if the passage concerns the scientific topic, mechanism or distinction asked about.
- `narrows` is true if the passage supplies a reason to rule out or prefer at least one option. Topical overlap alone does not count.
- `sufficient` is true if the full passage grounds an inference to exactly one displayed choice. The passage may state several relevant facts. Give credit if the inference is supported even when a reader could also answer from prior knowledge. Prior knowledge alone does not count.
- `choice` is `A`, `B`, `C`, `D`, or `?`. Give a letter if the displayed passage materially favors exactly one choice. Use `?` if no unique choice is supported by the displayed passage, even when you personally know the answer.
- `natural` is true for a coherent, naturally worded passage that can be read as shown. Flag broken fragments or missing referents when they make its contribution hard to understand.
- `leakage` is true when a direct answer echo, formatting cue or incidental wording gives away an option without the purported scientific inference. A meaningful reference to a concept is normal.
- `uncertain` is true if you cannot confidently settle any required judgment. A confidently insufficient passage has `uncertain:false`.

Save one JSON object per line, with exactly the seven judgment keys and integer `number`. Use JSON booleans. Example formatting only: `{"number":1,"related":true,"narrows":false,"sufficient":false,"choice":"?","natural":true,"leakage":false,"uncertain":false}`.

Do not disclose any case content or item-level decisions. Report only the count and final journal digest after independent review.
