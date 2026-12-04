# MAVEN-Arg misses the explicit event-role witness gate

Neither pretrained reviewer recovered a complete textual witness in any of the 24 selected development families. The joint count was **0/24**, with **0/12** on the hard families. The frozen thresholds were 18 and 8. This ends this prompt and source construction as a candidate for a matched architecture training experiment. [Registered witness gate](WITNESS_PROTOCOL.md) · [Exact aggregate](witness-aggregate.safe.json)

Each reviewer received 96 presentations. One article supplies two publisher-annotated occurrences of the same event type and role with distinct entities. Marking the other occurrence changes the correct entity. Each marker appears in both answer orders. A strict witness requires the correct entity and two unique verbatim spans grounded in the marked event and the correct entity. A family passes when all four presentations meet the criterion.

| Measure | Llama 3 8B Instruct | SmolLM2 1.7B Instruct |
| --- | ---: | ---: |
| Correct entity choice, all presentations | 50/96 | 33/96 |
| All four entity choices correct, families | 1/24 | 0/24 |
| Strict witness, presentations | 5/96 | 0/96 |
| Strict witness, families | 0/24 | 0/24 |
| Abstentions | 0/96 | 29/96 |
| Valid trigger span among answers | 7/96 | 0/67 |
| Valid entity span among answers | 30/96 | 10/67 |

For Llama, 24/48 entity choices are correct on the hard presentations and 26/48 on the others. SmolLM2 gets 17/48 and 16/48, with 14 and 15 abstentions. The four-view entity count already falls to one for Llama and zero for SmolLM2 before applying the quote check. Invalid quotes add a separate failure mode. Llama returns 50 nonverbatim and 18 ambiguous trigger snippets. SmolLM2 returns 7 nonverbatim, 18 ambiguous and 42 wrong-span triggers among its 67 answers. [Counts by reviewer and stratum](witness-aggregate.safe.json)

The earlier census established that the publisher labels contain enough structural examples in the sampled training data. This run tests the ability of two fixed reviewers to resolve those labels from the specified marked prompt and return auditable evidence. A different prompt, human annotation or a separately qualified source would require its own prospective test. The aggregate provides no KAM-versus-dot comparison. [Source census](SOURCE_RESULT.md)

A descriptive replay finds a strong preference for the first displayed option and little response to changing the marked event at fixed option order. [Answer-order and marker audit](OPTION_AUDIT.md)

## Reproduction

The two owner-side materializations produced identical manifests, blinded request tapes and grading-key commitments. The Llama and SmolLM2 CPU checks admitted all 96 presentations for each reviewer without truncating any article. Their maximum prompt lengths were 1,006 and 1,058 tokens. The GPU jobs used the pinned base checkpoints and deterministic BF16 decoding on separate non-Bala accounts. Each ran without access to the grading key in its worker inputs. The separate grader authenticated both sealed tapes before opening the owner key. [Source and worker package](witness/README.md)

| Stage | HPG job | Exit | Elapsed |
| --- | ---: | ---: | ---: |
| Llama tokenizer and request preflight | 54129147 | 0 | 16 s |
| SmolLM2 tokenizer and request preflight | 54129153 | 0 | 14 s |
| Llama blind GPU review | 54129517 | 0 | 77 s |
| SmolLM2 blind GPU review | 54129518 | 0 | 36 s |
| Owner-side aggregate | 54129861 | 0 | 2 s |

The aggregate SHA-256 is `8d9706075714e4ddf6524ae8dea2916cb4e4f2bf98b2d8c01c77fdbd3c4f79cd`. It records the sealed packet and reviewer receipt digests. The raw articles, grading key, model completion tapes and detailed execution receipts remain on HPG.
