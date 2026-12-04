# Publisher-test WikiSQL source for the held attention-edge comparison

The source qualifies **48 separate official-test components** for the same compact WikiSQL comparison. All earlier model comparisons in the registered WikiSQL fallback used publisher development. This CPU pass opened the pinned publisher test data for source checks and produced only aggregate counts. It wrote no candidate wire, scored no model, and assigned no experimental role. [Aggregate receipt](capacity.safe.json) · [Previous WikiSQL source and reservations](../oracle_value_path/wikisql_fallback/README.md)

| Source check | Count |
|---|---:|
| Publisher test tables / questions | 5,230 / 15,878 |
| Test components after exact alias and question closure | 4,246 |
| Test components linked to publisher development | 575 |
| Test components linked to the earlier reservation inventory | 1,693 |
| Included in both exclusion counts | 434 |
| Test components after exclusions | 2,412 |
| Test components inspected to reach the requested 48 | 123 |
| Test tables / unique question forms inspected | 125 / 276 |
| Model-independent singleton query answers inspected | 133 |
| Fully qualified compact source components | 48 |

The archive and every admitted member are individually hashed. The processor uses all 2,716 original development tables and all 8,421 development questions for identity joins. It reads the test tables, test questions, and test SQLite member. The development SQLite and original train files are passed over in compressed transport. The combined graph links released table IDs, supplied Wikipedia page IDs, normalized titles, normalized full-table contents with and without row order, and normalized repeated questions. Any connected test component linked to development or the complete historical fallback inventory is excluded. The fallback inventory covers WTQ/SQUALL, TabFact, FEVEROUS/TabVer, all official 2Wiki development, known earlier 2Wiki training use, and 16 named manifests. The new receipt reproduces the previous inventory projection in full. Exact exclusions cover these recorded identities. Redirects without an identifier, paraphrases, unrecorded historical sources and model pretraining remain outside the measured overlap. [Pinned publisher archive](https://github.com/salesforce/WikiSQL/blob/cffb423077756d04c1bac5bcd45167c86903fbcb/data.tar.bz2) · [Frozen earlier reservation count](../oracle_value_path/wikisql_fallback/qualification.safe.json)

For each candidate, the original author query must select one row under both the typed exact evaluator and the original read-only SQLite database. The target changes one nonpredicate answer cell using a native value from the same column. The sham changes a different nonselected cell in that column. Independently reconstructed SQLite worlds verify that only the target edit changes the answer. The three source worlds and both option mirrors maintain equal lengths with one contiguous token edit per intervention. The exact compact replay enforces six foil blocks, the verified pre-option token, and equal evidence and background sender counts, with every changed answer token in the evidence set. The first passing candidate from each deterministic unreserved family contributes one count. [Existing source edit construction](../oracle_value_path/wikisql_fallback/qualify.py) · [Attention-edge positions and controls](../oracle_value_path/wikisql_edge_bundle/PROTOCOL.md)

The qualifying aligned layouts span **577–6,320 tokens**. Their evidence and background bundles each contain **127–191 sender tokens**, with **11–23 receiver rows**. Edits change **one to four tokens**. Four cases have numeric answers, three have multiple filters and on two cases the in-column plurality heuristic changes with the intended answer. The source census stops at the requested capacity. The selected profiles describe the first passing cohort and do not estimate feasibility rates over all 2,412 unreserved components. The native reader's competence on this cohort remains unmeasured.

## Owner-local replay

Use the pinned publisher archive, the tokenizers 0.22.2 Llama tokenizer, Python 3.11 with PyArrow and PyTorch, and the exact reservation inputs in the prior qualification. Provide an empty mode-0700 output folder and a separate mode-0600 order key with exactly 32 bytes. Reuse the exact original key to reproduce the receipt byte for byte. The archive must be mode 0600. The loader authenticates the original fallback receipt before comparing all prior reservations.

```sh
python3.11 -B qualify_held.py --archive "$WIKISQL" --tokenizer "$TOKENIZER" \
  --out "$EMPTY_OWNER_OUTPUT" --blind-key "$OWNER_ORDER_KEY" \
  --reserve-wtq "$WTQ" --reserve-tabfact "$TABFACT_PAGE_CATALOG" \
  --reserve-tabver "$TABVER_DEV" --reserve-tabver "$TABVER_TRAIN" \
  --reserve-oracle-parent "$ARCHIVED_ORACLE_MANIFEST" \
  --reserve-twowiki-dev "$TWOWIKI_DEV" --reserve-twowiki-train "$TWOWIKI_TRAIN" \
  --reserve "$EARLIER_RESERVATION"
cmp capacity.safe.json "$EMPTY_OWNER_OUTPUT/capacity.safe.json"
```

Repeat `--reserve` for each of the 16 pinned manifests in the safe receipt. The package contains only source code, hashes and aggregate measurements. It contains no question or option strings, test identities, layouts, private keys or per-case outcomes.

## Prepare a private reader and grading handoff

After the development decision authorizes a held test, run the separate `materialize_held.py` command using the same arguments as `qualify_held.py` plus `--verified-capacity /absolute/path/to/capacity.safe.json`. Supply the same original private order key and a new empty owner output directory. The command requires the exact published capacity receipt and source code, replays the full source and reservation checks, then compares every search count and retained-profile summary. The original capacity receipt contains no case-level commitments. Fixed inputs, fixed code, the original private order key and the deterministic replay establish the output roster.

The command releases the whole `handoff/` directory atomically. Its `handoff.safe.json` records the digest of each output. The `worker/` directory contains one file of aligned token arrays and another file of sender and receiver coordinates. Case handles are owner-keyed, world order stays opaque, and every world carries two mirrors in the fixed order. The `owner/` directory contains the separate world orientation sheet. It binds the same case handles and distinct source-family handles to the factual, changed and sham roles and the two expected labels. All files and directories use owner-only modes. Keep the orientation sheet in owner custody until worker scores are sealed.

The held native scorer can call `load_worker(handoff_directory, expected_manifest_sha256)` from `materialize_held.py`. It authenticates the manifest and both worker sheets without opening the orientation directory. Each case supplies `id`, `width`, `preoption`, `receiver`, `evidence`, `background` and `worlds`. Enumerate the three `worlds` by index and score the two token arrays in each unchanged order. The owner grader checks the orientation file against its manifest hash, then uses `validate_orientation(orientation, case_ids)` before interpreting indexed scores. A held scorer needs its own stock-reference receipt; the old development runner pins a different source manifest.

```sh
python3.11 -B fixture_materialize.py "$TOKENIZER"
```

The generated fixture runs the actual SQLite qualifier and strict renderer on two invented table families, reproduces their handoff, rejects malformed geometry and answer orientation, and verifies worker access after detaching the grading directory.

The Flash removal arm passed the predeclared development criterion. The production handoff was then materialized under the newly frozen held protocol. The native worker reads indexed worlds and the scorer grades in separate owner custody. [Held protocol](HELD_PROTOCOL.md) · [Native and owner replay instructions](RUN_HELD_FLASH.md)
