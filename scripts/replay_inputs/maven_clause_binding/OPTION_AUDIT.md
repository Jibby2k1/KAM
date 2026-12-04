# Moving the event marker rarely changed the selected entity

In a descriptive replay of the existing MAVEN responses, Llama chose option A on **80/96** presentations. SmolLM2 chose it on **65/67** answered presentations. When the displayed options stayed in the same order and the marked event changed, Llama kept the same entity in **46/48** pairs with two decisions. SmolLM2 kept the same entity in **32/32** pairs with two decisions. Another 16 SmolLM2 pairs contain an abstention. The publisher labels require choosing the other entity at the other marked event. [Count-only audit](option-audit.safe.json)

| Paired observation | Llama | SmolLM2 |
| --- | ---: | ---: |
| Answered A over all answered presentations | 80/96 | 65/67 |
| Same displayed letter with the entities reversed, per marked event | 32/48 | 29/48 |
| Same chosen entity after moving the event marker, at a fixed option order | 46/48 | 32/32 |
| Correct on both event markers in both option orders | 1/24 | 0/24 |
| Correct in all four views with the required quotes | 0/24 | 0/24 |

An identical displayed letter after the entities swap changes the chosen entity. Conversely, holding the option order fixed isolates whether the model changes its entity choice when the event marker changes. The two counts show answer-position preference and weak marker tracking in these outputs. The conclusions concern the registered prompts and decoding. The audit grades the choices before requiring valid quotes in the same responses. Separate decoding with a different prompt could behave differently. The original strict witness gate and its stop decision stand. [Registered result](WITNESS_RESULT.md)

The HPG CPU audit `54130632` completed in 2 seconds. The owner process independently verified both original source materializations, both blinded reviewer tapes and the registered aggregate before writing the new report. Both replays produced byte-identical aggregates with SHA-256 `64f0a65fd3b52b81e4182e17280c63f43b1f05ddb3b9d1f7b4940ceee55f078a`. It used the existing outputs and ran no model inference. [Audit source](witness/audit_options.py) · [Invented mirror fixture](witness/fixture_options.py) · [Owner-only batch](witness/audit-options.sbatch)
