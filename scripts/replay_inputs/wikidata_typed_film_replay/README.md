# Exact chronological replay of film-title ownership

The chronological typed index matched the independent direct-scan snapshot
oracle on all 18 endpoint owner sets. It recovered all four unique-to-ambiguous
aliases across both dates, preserved all four stable singleton controls, and
returned unknown at both dates for one stable alias from a different source
family that had no owner in the destination scope. Exact singleton identity
matched 12/12 while the action agreed on 12/12 known, 4/4 ambiguous, and 2/2
unknown views.

The early snapshot and last-writer policy each missed all four later ambiguous
actions. The deliberate lookahead control used the late snapshot for early
reads and missed all four early singleton identities. All three controls
matched 4/8 individual transition views and 0/4 paired transition aliases.

Twenty exact revisions were at or before their corresponding source cutoffs.
Four earlier missing records passed the source's recorded-before lineage
rule. One unresolved group stayed excluded. The replay checked all nine
aliases immediately before and after the later ingest and found identical
answers with both within-tick write orders. Those checks concern ingestion of
two pinned captures. The pilot has no resolved event chronology between them.

Families were selected because the frozen captures show a transition and a
disjoint control. Both dates therefore inform which fixed queries are scored.
Only observed revisions reach the chronological writer at each replay tick.
The reader is an exact index for a supplied scope and a fully specified
alias. It uses no trained routing and does not measure accuracy on open
queries, global Wikidata aliases, model generalization or inference speed.

Run the aggregate verifier without the private source cache:

~~~sh
python3 verify_aggregate.py
~~~

Exact replay requires Python 3.10 or newer and the preexisting, pinned
source directory, including the previously verified API caches. The
generated mechanics fixture runs with the same interpreter.

~~~sh
python3 replay.py --fixture
python3 replay.py --source PATH_TO_VERIFIED_SOURCE --output FRESH_AGGREGATE.json
~~~

The package contains aggregate counts and exact study source. It omits the
cached inputs and any per-entity, per-alias, or per-view text or identifiers.
