# Code selection and unrestricted token production on the same logits

E551 uses the sealed output of E548's 64 generated assistant-prefill pairs. An independent CPU tokenizer replay first checks all 128 source rows. The declared answer appends one token without changing any of the 56 existing prompt IDs, and the model scored from the final prefill position. E551 reproduces the original full-vocabulary count and NLL exactly to the stated numerical tolerance. It computes secondary scores using the tokenizer's 13 exact lowercase codes and 28 exact one-token case spellings.

| Readout | Factual world 0 | Factual world 1 |
| --- | ---: | ---: |
| Full-vocabulary exact first token | 0/64 | 0/64 |
| Correct canonical code within the fixed roster | 64/64 | 64/64 |
| Correct code identity after summing admitted case variants | 64/64 | 64/64 |
| Full-vocabulary winner outside all admitted code spellings | 64/64 | 64/64 |
| Mean canonical code roster probability | 0.6505% | 0.8348% |
| Mean loss conditional on the canonical roster | 0.000529 | 0.001207 |
| Mean negative log roster mass | 6.270590 | 6.532883 |
| Mean full-vocabulary NLL | 6.271119 | 6.534091 |

The correct canonical code beats the alternative in both worlds in all 64 pairs, with no ties. Accepting the declared case variants leaves all unrestricted winners outside the roster. The two conditional loss components and the full-vocabulary exact criterion measure different features of the same outputs. The E548 gate remains failed. E551 used only sealed calibration logits and their original grade keys, with no model, activation, donor, native or held score involved.

The first diagnostic job **53924990** stopped at canonical tokenizer path validation. The retry **53925632** resolved the existing file alias, verified the same tokenizer hash and completed with the unchanged source stage. [Public aggregate](code-membership.safe.json) · [Independent source check](prefix-alignment.safe.json) · [Frozen method](PROSPECTIVE_E551.md) · [Exact readout proof](../lexical_roster_readout_lean/README.md)
