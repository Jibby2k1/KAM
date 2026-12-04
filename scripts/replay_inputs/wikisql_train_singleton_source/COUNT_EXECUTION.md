# Execute the publisher-train source count

Use the exact archive, the three independently checked member seals and the original E641 lock and development receipt. Keep archive and output in separate owner-controlled locations. The archive reader materializes only the three committed train files and the two previously authorized development JSONL files in a temporary private directory. It verifies the hashes before any member is parsed. It discards the author-test members and the development database while advancing the compressed transport. The temporary files are removed after the source-only count. [Fixed inputs and scope](COUNT_PROTOCOL.md) · [Train member seal](member-seal.safe.json)

On PYTHONPATH, include the original E641 code stage, original singleton source comparator and original WikiSQL family-reservation module, plus this directory. Use the unchanged archived E641 stage where its checksum manifest verifies exactly. The optional old test bundle supplies only authenticated table memberships. Give all three public authority receipts when supplying that bundle. A missing bundle invokes the explicit development-only conditional scope. An invalid supplied commitment stops. [Historical test reservation input](HISTORICAL_TEST.md) · [Typed graph](SOURCE_GRAPH.md) · [Fixed winner ordering](CENSUS.md)

The operating command takes these arguments.

    python3.11 -B -W error run_train_singleton_source.py
        --protocol COUNT_PROTOCOL.md
        --protocol-sha256 186f7c6102eefb590de1df7945deea40283424482ba607e4ec8ff8d919a6c99c
        --member-seal member-seal.safe.json
        --e641-lock ORIGINAL_E641_SOURCE_LOCK --e641-receipt ORIGINAL_E641_SAFE_RECEIPT
        --archive OWNER_AUTHOR_ARCHIVE --output NEW_PRIVATE_ABSOLUTE_OUTPUT_PATH
        --old-table-bundle OWNER_PRIOR_TABLE_ID_BUNDLE --old-half-qualification ORIGINAL_HALF_SAFE
        --old-first-capacity ORIGINAL_FIRST_SAFE --old-second-capacity ORIGINAL_SECOND_SAFE

Pass canonical absolute paths, an owner mode-0600 archive and a fresh mode-0700 output parent. The output is the aggregate only and the worker logs its digest. Historical archiving preserves all original transitive membership and keeps raw table identities inside the owner process. The worker does no native tokenization, fitting, proposal ranking or model score. The generated graph, verified history and census fixtures exercise the phase boundary before actual archive work.
