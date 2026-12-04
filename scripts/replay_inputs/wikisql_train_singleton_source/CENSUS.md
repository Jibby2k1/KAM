# Publisher-train singleton source count

This pure census accepts authenticated in-memory WikiSQL table and question records, the immutable publisher-train SQLite connection, and the caller's already-closed historical component graph. It does no acquisition, file parsing, source role selection, tokenization, model execution, or output writing. The caller verifies the exact member seals and names the historical coverage in the owner receipt.

```python
result = census(
    raw_tables, raw_queries, connection, component_by_table,
    reserved_components=reserved_roots,
    unresolved_components=explicit_unresolved_roots,
)
```

`component_by_table` maps every admitted current table ID to its final transitive root, including tables with no queries. `reserved_roots` and `explicit_unresolved_roots` may include history-only roots. A physically unrelated historical footprint that cannot be reconstructed belongs in caller provenance. A known ambiguous identity join can instead be carried as an explicitly unresolved current root. The two flags are reported separately and excluded as a union. Supply the exact existing E641 settings `PRAGMA query_only=ON` and `PRAGMA trusted_schema=OFF`.

After exclusion, physical tables and normalized question groups are processed in the original order. Each candidate must pass the exact E641 table, SQL coordinate, and pair criteria. The original stronger-first/hash priority selects at most one pair per component before the existing singleton and literal screen examines it. The result contains the E641 winner counts, selected output arities, and the ordered singleton and lexical attrition. It retains the original masked-question-shell and whole-table answer uniqueness sensitivities. The fixed passing capacity is 48 primary-complete components. Actual role assignment, native reader competence, and publisher-split transfer remain separate questions.

If older exact test-reservation sidecars are unavailable, the caller identifies its aggregate as development-only historical scope. The owner's input step keeps the publisher-test members and old score tapes sealed. The pure census has no interfaces for either.

Run the generated fixture with the pinned `wikisql_structured_source/` and `wikisql_singleton_association/` modules on `PYTHONPATH`. It uses invented records and SQLite in memory, checks same-input parity with the original E641 comparator, verifies winner priority before singleton admission, exact 47/48 boundary behavior, transitive root exclusion, and safe-output custody.
