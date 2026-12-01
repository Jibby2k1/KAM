# Recorded Wikidata alias ownership

This source audit checks whether fixed Wikidata entity groups support exact, date-sensitive typed retrieval. The records concern English labels and aliases inside each frozen entity roster. The time field is Wikidata's recorded revision time. The structured data is CC0. [Wikidata terms](https://www.wikidata.org/wiki/Wikidata:Licensing) · [Revision API](https://www.mediawiki.org/wiki/API:Revisions)

## Five original identity groups

Resolve 16 distinct exact English Wikipedia sitelinks. Of 32 fixed cutoff slots, 29 have verified revision metadata. The raw serialization test fails to reproduce the publisher's nominal content digest. In a separately fixed check, compare the recorded QID, revision ID, timestamp and nominal SHA1, then require exact equality of the English projection through the Action API and revision-keyed Special:EntityData JSON. Verify 28 snapshots across complete or identity-complete scopes. All three originally complete groups yield zero strict one-to-two owner changes with a disjoint stable control. The original advancement criterion misses. [Protocol](projection-protocol.json) · [Snapshot commitments and count outcome](audited-v1/projection-aggregate.json) · [Publisher content table](https://www.mediawiki.org/wiki/Manual:Content_table) · [EntityData interface](https://www.wikidata.org/wiki/Wikidata:Data_access#Linked_Data_Interface)

A chronology sensitivity checks two previously unresolved identities using public recorded lineage. The first recorded revisions are parent-zero, their bounded public logs pass the exclusion rule, and three fixed earlier slots qualify as before first recorded revision. In the closed X roster, one apparent one-to-two change on the narrowed roster becomes a one-to-three change including one additional verified later snapshot. One same-owner stable control is sufficient to witness disjointness. This is a source-local membership change at the stated cutoffs. Historical network visibility, suppressed revisions and real-world entity existence remain outside the record. [Lineage rule](creation-protocol.json) · [Recorded owner-count sensitivity](audited-v1/owner-growth-counts.json)

## Independent film title groups

Freeze 15 distinct exact titles in five film groups, disjoint from the first study, at 2014 and 2024 cutoffs. Four groups qualify with a retained old owner, exactly one additional owner and a disjoint stable singleton control. Each also qualifies on canonical English labels alone. One group remains unresolved under the bounded lineage rule. Verify 20 dual snapshots across the four complete groups. The fixed two-group feasibility threshold passes for a small typed pilot. [Film protocol](film_title_transfer/protocol.json) · [Counts](film_title_transfer/fixed-v1/aggregate.json)

The first replay reached a documented empty-array representation for an empty aliases language map. The continuation explicitly treats only an exact empty array as an empty map, verifies both exact projections and retains the original groups and count rules. Across the two interfaces one field needed that normalization. A nonempty unexpected array fails validation. [Serialization documentation](https://www.mediawiki.org/wiki/Wikibase/API/en) · [Continuation receipt](film_title_transfer/fixed-v1/projection-schema-receipt.json)

## Replay

Run the offline aggregate verifier from any directory with Python 3.11 or newer.

~~~sh
python3 -B scripts/replay_inputs/wikidata_recorded_alias_ownership/verify.py
~~~

The metadata, dual-projection and lineage scripts are included for independent reproduction. Copy this directory to a separate scratch location. Original receipts already provide the pinned history, lineage and selection rows. In that scratch copy run the following to fetch the revision-keyed public JSON, validate the projection and rederive the outputs. Only aggregate receipts and hashes are committed here. The scripts create private raw-response paths in scratch. An exact rerun compares structured projections. Raw response formatting can change while the logical content stays equal, so originally collected raw response hashes may differ.

~~~sh
python3 -B project.py --work audited-v1 --metadata metadata-protocol.json --body body-protocol.json --projection projection-protocol.json
python3 -B recorded_absence.py
python3 -B owner_counts.py
python3 -B film_title_transfer/run_projection.py --work film_title_transfer/fixed-v1
~~~

For a fresh collection, use resolve.py to resolve titles and retrieve the fixed cutoff metadata, then bodies.py select for the original roster. The first metadata stage and the film lineage stage can also be replayed from a clean scratch tree using their command-line help. Verify data availability and version pins before using the generated inputs. The archived hashes characterize this collection. The evidence tests structured recorded ownership and leave open-answer resolution and global uniqueness to separate studies.
