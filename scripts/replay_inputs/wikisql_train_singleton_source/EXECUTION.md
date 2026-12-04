# Seal the WikiSQL publisher-train archive members

The operator is passively bound to the prospect at SHA-256 `99f01afcd8488ebb7719b464b76f512f2098bbcf9dbf4112387f5f3081316093`, the exact previous E641 source lock and development aggregate, and the original 26,164,664-byte compressed author archive. `seal_train_members.py` is a bounded adaptation of E641's `verified_member_stream`. It verifies the same 10 TAR headers and 184,821,760 expanded bytes. The outer archive hash fixes member offsets and order. All nine literal members and the single `data` directory must be present. Parent traversal, links, nonregular entries, unsafe TAR permissions, redundant canonical paths, checksum drift, nonzero padding and malformed end markers all stop admission before any receipt.

The only three member-level hashes are those for `data/train.jsonl`, `data/train.tables.jsonl`, and `data/train.db`. The reader discards other payload blocks as the compressed stream advances. It neither interprets nor hashes those logical member payloads. The compressed archive digest necessarily authenticates the entire compressed snapshot. There is no publisher-row parser, SQL engine, network client or member writer in this stage.

## Owner command

Use an existing exact archive with mode `0600`, and a new absolute output filename under an owner-mode `0700` directory. Use the fixed public E641 metadata paths below. The operator prints only the digest of the exclusive aggregate file on success.

```sh
python3.11 -B -W error fixture_seal_train_members.py

python3.11 -B -W error seal_train_members.py \
  --protocol "$checkout/scripts/replay_inputs/wikisql_train_singleton_source/PROTOCOL.md" \
  --protocol-sha256 99f01afcd8488ebb7719b464b76f512f2098bbcf9dbf4112387f5f3081316093 \
  --e641-lock "$checkout/scripts/replay_inputs/wikisql_structured_source/SOURCE_LOCK.json" \
  --e641-receipt "$checkout/scripts/replay_inputs/wikisql_structured_source/receipts/development-source.safe.json" \
  --archive "$owner_exact_archive" --output "$owner_new_receipt"
```

`kam-wikisql-publisher-train-member-seal-v1` has `archive_bytes`, `archive_sha256`, `publisher_revision`, `protocol_sha256`, `e641_lock_sha256`, `e641_receipt_sha256`, `e641_transport_code_sha256`, and `operator_sha256`. It reports `tar_headers`, `expanded_bytes`, `nontrain_members_traversed`, and a `train_members` map with exactly three `{bytes,sha256}` records. `train_members_parsed`, `nontrain_member_hashes_computed`, `nontrain_members_parsed`, and `any_members_materialized` are false. A later admission should independently pin the receipt SHA-256 and this executable's SHA-256. A failed run leaves no receipt. The generated fixture checked malformed links and TAR structure, corrupt skipped payloads, correct train hashes for uninterpreted bytes, exact authority failure, private mode, and no extra publication files. The public protocol, E641 lock and E641 aggregate authenticate locally without invoking archive access.

## Later source-graph input shape

Build the next owner phase separately after its exact seal and source prospect authenticate. A natural internal record is `(publisher_revision, source_split, table_id, typed_aliases)`, where `typed_aliases` follow E641 table ID, Wikipedia page ID, normalized title, normalized full ordered bank, normalized full row-permuted bank, and normalized original question identities. Register exact historic member table keys and preserve their preexisting component relationships. Join on typed keys only. An earlier case listing several independent documents does not itself join the documents. Keep current and historical ineligible nodes that can bridge components. After closing all admitted transitive links, remove every final component touching a reserved member. Store owner membership separate from safe overlap totals.

Reuse the old fall­back reservation inventory and original exact test source seals. The first and second inspected prefixes are 123 and 109 roots, the third reserves 101 roots from the original ascending half pool, and the separate triad reserve is all 384 roots. Preserve all publisher-development identities. The old `prefix-reservation.private.json` and triad family reservation carry opaque table memberships rather than complete title, bank, and question alias projections. Public aggregate receipts alone do not reconstruct cross-split aliases. For an exact new join, use an authenticated prior alias sidecar where available. A new test-row or publisher-metadata replay requires a separate source scope. If that projection is unavailable, an exact table-ID-only join remains a limited diagnostic and the other named historical coverage must remain unresolved.

For admitted train candidates, use original physical publisher row and source question order for joins. Verify canonical typed and immutable SQLite executions on the same complete table, then apply the original within-component winner ordering before the singleton screen. Keep the 48-component source-design floor. A passing count does not assign roles, test tokenizer geometry or authorize scoring. Confirmation remains separately scoped.
