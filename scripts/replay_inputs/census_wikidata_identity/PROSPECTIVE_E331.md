# E331 | Current Wikidata identities for the frozen Census roster

This gate asks whether the second official Census frame contains enough uniquely matched Wikidata identities to justify separate historical metadata work. Both the original E317 scope and E329’s verified 16+16 roster remain intact. E329 contributes six two-member cross-state Census name components and four singleton components per role. E331 uses the full fixed roster, with the roster and prior exact reservation hashes pinned in SOURCE_DESIGN_E331.json.

## Identity and official route

Perform at most four serial GETs to https://query.wikidata.org/sparql, two disjoint groups of eight Census codes per role. Each bound code has exactly two spellings: seven ASCII digits and the same digits with a hyphen after position two. Ask for the exact P774 literal and its item URI. Use the statement graph and the normal and preferred ranks. The abbreviated direct claim view may omit a normal statement when a preferred statement exists, so it would give a different ambiguity census. The statement query excludes deprecated ranks. No property other than P774 enters the query. No label, sitelink, population amount, edit, history, identifier search or other endpoint enters this stage. [Official WDQS user manual](https://www.mediawiki.org/wiki/Wikidata_query_service/User_Manual) · [Official WDQS API](https://www.wikidata.org/wiki/Wikidata:SPARQL_query_service/API) · [P774 definition and format](https://www.wikidata.org/wiki/Property:P774) · [Wikibase RDF mapping](https://www.mediawiki.org/wiki/Wikibase/Indexing/RDF_Dump_Format).

Use the registered project User-Agent and the standard SPARQL JSON MIME. Require HTTPS, the exact initial route/URL, no redirects, no retries, two seconds between successive starts, 12 seconds across each actual GET and read, and at most 60 seconds for the request phase. No repeating a stopped attempt. Read at most 24,576 bytes per response and 98,304 bytes total, with a 64-binding cap per response and a server query limit of 65 solely to detect overflow. The accepted schema permits only the projected bindings and optional exact string datatype, checks literal membership in that batch before normalization, and rejects conflicts in transport or serialization. Retain only event timings, HTTP status, byte counts, safe stop categories and aggregate counts. No raw replies, IDs, names or queries leave owner custody. [Wikimedia User-Agent policy](https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy).

## Decision and custody

On all four successful replies, collapse the two registered spellings only when they point to the same item. Count each original input code as unmapped, unique or ambiguous. Detect a QID attached to multiple input codes over all four replies, including across roles, before making role decisions. Block the whole name component when any member is unmapped, ambiguous, shares a QID across codes, or hits an exact prior GEOID/QID reservation. The prior reservation set uses only already attested exact scope, including E106’s verified dependence on E103. Its source titles stay local and do not participate in a new query. Confirmations and development are reported separately, with nonexclusive whole-component blocks. A role must have at least 12 usable unique IDs and four complete two-member components. Both roles must pass for potential later eligibility. A transport or parse stop produces no owner mapping projection and no purported full-cohort counts. A complete but low-capacity census remains a source result.

A positive result concerns a current WDQS indexed assertion. It cannot validate the identity at a past date, external completeness, a semantic namesake label, or a historical population statement. An unmapped code is unresolved in this bounded lookup. A later history study would separately verify page identity, stable exact P774 and dated revision digests.

## Generated validation and owner run

Run the generated-only fixture with Python 3.9 or newer.

    python3 -B fixture_map_e331.py

After separately authorized owner-local review of the unchanged seals, the command for one native attempt is below. Inputs are the two owner-only E329 files. There is no network-ready stage without this deliberate command. Choose a fresh output path for that attempt.

    python3 -B map_e331.py \
      --roster /private/tmp/kam-dec01/census_frame_confirmation_e329/owner-run-v1/owner-only/roster.json \
      --prior /private/tmp/kam-dec01/census_frame_confirmation_e329/owner-run-v1/owner-only/prior-exact-reservations.json \
      --output /private/tmp/kam-dec01/census_wikidata_mapping_e331/owner-attempt-v1 \
      --authorization owner-local-e331-current-p774-only

The public-safe output is aggregate.safe.json. The private membership commitment can be checked against identity-projection.owner-only.json after a complete response; that file and the raw inputs stay local. This stage has made zero native calls and has read neither owner-only input.
