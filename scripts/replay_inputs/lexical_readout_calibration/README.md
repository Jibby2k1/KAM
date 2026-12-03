# Lexical evidence and the exact output token

E535 locked 64 new generated cue-switch families. Each has two worlds and an exact requested first-token ID. Untouched Llama 3 8B Instruct scored **0/64** exact first tokens in both worlds and mean NLL **1.5362** and **1.6162**. The registered screen required 52 correct per world, 48 correct pairs, and mean NLL at most 1 in each world. The screen stopped before activation intervention or held evaluation.

E542 reexamined the same sealed logits using the fixed 13-code roster. Write \(m=\ell(c_{\mathrm{correct}})-\ell(c_{\mathrm{alternate}})\) for the signed margin. All 64 pairs have \(m>0\) in both worlds, and the target ranks first among the 13 registered code tokens at every endpoint. The mean smaller margin in a pair is **11.5076** logits. Across the full vocabulary, the target ranks second on 55 of 64 rows in each world. A token that spells a roster code with different case wins full-vocabulary first on **54/64** and **60/64** rows respectively. These last counts describe the output category and do not assert exact code identity.

This retrospective decomposition distinguishes preference for the factual code within a candidate vocabulary from free first-token production. The original grade remains in force. No key or value was edited.

E548 tests a fixed assistant prefill on 64 further generated families. With the same unrestricted criterion, both worlds score **0/64** with NLL **6.2711** and **6.5341**. The changed prompt and families give a fresh qualification result. They do not isolate the effect of the prefill. The planned downstream donor study remained closed.

The later E551 breakdown finds **64/64** correct pairs under the fixed 13-code comparison, with every unrestricted winner outside the 28 exact one-token code spellings. [Sealed readout breakdown](../lexical_prefill_membership/README.md)

HiPerGator jobs **53913260** (Joel RTX), **53913906** (CPU grading), **53915215** (CPU diagnostic), **53921909** (Joel RTX) and **53922749** (CPU grading) completed. The public receipts are aggregate only. [Fixed competence gate](PROSPECTIVE_E535.md) · [Diagnostic plan](PROSPECTIVE_E542.md) · [Gate receipt](calibration-decision.safe.json) · [Format receipt](format.safe.json) · [Fresh prefill plan](PROSPECTIVE_E548.md) · [Fresh prefill grade](assistant-prefill-decision.safe.json)
