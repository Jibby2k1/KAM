# Blinded sentence sufficiency on the DocRED source census

The structural census qualified same-type opposite-order candidate pairs in all three families. This follow-up froze eight kinship, eight containment and four organization pairs. Two independent blinded assistant passes each saw the same 40 single nominated evidence sentences after both endpoint spans were replaced by neutral markers. The row order, marker assignment and choice order were independently randomized. The reviewers worked separately with only their assigned packet, the directness rubric and blank verdicts. [Source census](../docred_train_role_source/README.md) · [Review protocol](protocol.json)

A pair needed both source sentences to explicitly establish the publisher's directed relation for both reviewers. Three of eight kinship pairs, one of eight containment pairs and zero of four organization pairs passed. The four-pair minimum in every family therefore missed. Both reviewers gave the same canonical direction in 35/40 witnesses and agreed that 17/40 explicitly supported the publisher's direction. The first-pass label describes sufficiency of the masked single sentence under this rubric. Full document annotations and evidence beyond the shown sentence have different scope. Model evaluation remains sealed. [Count outcome](receipts/aggregate.json) · [A/B vote seal](receipts/votes-seal.json)

The author training source and underlying Wikipedia have separate reuse conditions. The release contains only protocol, code, hashes and counts. The private packet and review artifacts are prerequisites when independently verifying the original verdict join.

~~~sh
python3 grade.py fixture
python3 grade.py aggregate --work "$ORIGINAL_REVIEW" --output "$FRESH_AGGREGATE"
cmp receipts/aggregate.json "$FRESH_AGGREGATE"
~~~

Use Python 3.11 or newer for a new packet preparation and source audit. Run prepare.py with the authorized original DocRED and FewRel train paths. A fresh private randomization produces different packet hashes.
