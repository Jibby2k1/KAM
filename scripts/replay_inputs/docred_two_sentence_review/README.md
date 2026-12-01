# Blinded role review using two DocRED evidence sentences

A separately frozen structural audit found 13 kinship, 38 containment and one organization pair among publisher relations with exactly two nominated evidence sentences after previous-source exclusion. The organization upper bound was one, so the three-family gate missed. [Independent two-sentence structural census](../docred_two_sentence_source/README.md)

The limited two-family follow-up required the two endpoint anchors to occur in distinct nominated sentences. The eligible source contains 12 kinship and 19 containment pairs under that boundary. Freeze eight pairs per family. Two blinded assistants independently adjudicated the same 32 witnesses with masked endpoint names and independently randomized packet and answer order. Both members of a pair had to receive the publisher direction with an explicit evidence rating from both reviewers.

The result is **2/8 kinship** and **1/8 containment** complete qualified pairs. The four-pair minimum in each family missed. Direction agreement was **30/32** witnesses, and **11/32** jointly received an explicit correct direction. This is an evidence-sufficiency pilot on the registered masked presentation. Full document contexts and human fact checking have different scopes. [Scope and review rule](protocol.json) · [Aggregate](receipts/aggregate.json)

The public replay files omit every underlying sentence, opaque row ID and individual vote. Verify original results from authorized private source contents with the grader. Packet creation uses the preexisting pinned training and original census caches.

~~~sh
python3 grade.py fixture
python3 grade.py aggregate --work "$AUTHORIZED_PRIVATE_REVIEW" --output "$FRESH_AGGREGATE"
cmp receipts/aggregate.json "$FRESH_AGGREGATE"
~~~
