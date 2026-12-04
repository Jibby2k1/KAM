# Generated precipitation context and leakage fixture

The fixture uses four invented station identities and four future date identities. No NOAA records or model outputs enter its checks. Two opaque station cues and two opaque date cues define the four questions, each rendered as a separate reader prompt. Per mirror and orientation the unmodified evidence packets are byte-identical across those questions. The four remaining rows provide fixed scope distractors. [Fixture source](fixture_context.py) · [Transfer design](TRANSFER_DESIGN.md)

| World | Intervened rows | What the typed grader can determine |
| --- | --- | --- |
| Full | All four target records retain exact primary and verification-copy amounts | The question has one exact station/date match and a valid precipitation category. |
| Hide all four | The primary amount and verification copy at all four target scopes become unavailable | The queried scope remains identifiable. All 16 four-scope outcome assignments remain consistent with the hidden view. |
| Rescue target | The queried row recovers its exact measured amount and copy in the original slot | One exact-scope measurement determines the category. |
| Same-category sham | The same restoration slot carries a verified generated measurement that matches only one of the two scope factors | The inserted measurement has the target category, while the exact requested scope remains unsupported. |

The audit renders all 16 precipitation assignments across the same four focal scopes, including both checkerboard orientations and all 14 noncheckerboard patterns. For every fixed question and layout, the hidden prompt is byte-identical across all 16. Every world has eight unique scope rows, two packets and the same question and option syntax. The model-facing string carries no scoring role, world name, private orientation or grouping marker. The unavailable sentinel is visible as an evidence state. The audit rejects both an injected role line and a verification-copy payload left visible after masking its primary field. A generated same-category sham uses the hidden target category for matching in the experiment builder. Its visible value can match the right category by design, so evidence sufficiency is graded by exact scope and a category-only result on the sham cannot establish evidence use.

Six independent toggles mirror station aliases, date aliases, question cue order, candidate-packet order, within-packet record order and answer-option order. Each toggle has a direct unit check. The joint audit covers 64 toggled layouts × 16 outcome assignments × 4 questions × 4 worlds, or 16,384 prompt instances. The two outcome options are fixed phrases. Swapping their order preserves total budget while their internal label spans can differ.

Packet membership is a fixed balanced checkerboard over the four scope coordinates. Both station-only and date-only rules see one focal row in each packet for every cue. The precipitation assignments vary independently of that packet checkerboard. Packet retrieval and weather-category choice are separate scores. Reading the hidden packet that contains the requested station/date is possible using the visible scopes. Grouping the packets by measured category could itself expose the answer after amounts are masked. The affine lower bound therefore concerns scoring fixed outcome keys under the specified additive query representation. Evidence-packet retrieval on another layout needs its own check of what the packet assignment encodes. [Formal checkerboard controls](../natural_checkerboard_lean/README.md)

## Rendered geometry

All prompts are 599 ASCII bytes. With truncation, padding and special tokens disabled, the audit also encodes every complete prompt with each supplied tokenizer and checks the absolute token-index spans of every station, date, value and copy field. For the two checked tokenizer files the total prompt length and all 32 evidence-field spans were constant over every mirror, question, orientation and intervention.

| Cached tokenizer | Tokens per prompt | Tokenizer JSON SHA-256 |
| --- | ---: | --- |
| Llama | 249 | `c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78` |
| E5 | 185 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |

The shipped Llama chat template preserved the complete 249-token body and added five user-header and five assistant-boundary tokens, for 259 tokens total. Every evidence-field coordinate shifted by exactly five. Across 12,288 world-versus-hidden comparisons, the changed token indices shifted by the same amount and stayed within the rendered scope or payload fields registered for the intervention. Bare A and B appended to the empty assistant turn as exactly one token each, with IDs 32 and 33. The Llama template came from tokenizer config SHA-256 `f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94`. A separate local Transformers replay matched the wrapped text and token arrays for all 2,048 prompts drawn from both checkerboard orientations and all four worlds and mirror combinations. [Shared pinned wrapper](reader_tokens.py)

```sh
python3.11 -B fixture_context.py
python3.11 -B fixture_context.py --tokenizer "$LLAMA_TOKENIZER_JSON" --tokenizer "$E5_TOKENIZER_JSON"
python3.11 -B fixture_context.py --llama-chat-tokenizer "$LLAMA_TOKENIZER_JSON" \
  --llama-chat-config "$LLAMA_TOKENIZER_CONFIG"
```

The tokenizer run used `tokenizers` 0.22.2. Future native four-world materials need immutable source and donor checks, the same geometry checks under the actual inference wrapper, and an exact-scope grader. The released native development source supports the separate full-versus-target-only competence test. [Competence and donor design](reader_competence.md)
