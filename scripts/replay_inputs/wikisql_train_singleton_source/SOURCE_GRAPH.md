# Typed WikiSQL source graph for the publisher-train count

This pure graph is for the registered phase-2 count, SHA-256 `186f7c6102eefb590de1df7945deea40283424482ba607e4ec8ff8d919a6c99c`. The caller must authenticate the source projections and role registry before constructing any graph inputs. The graph stores and compares typed metadata in memory and issues neither a candidate draw nor authorization for evaluation. It does no archive, SQLite, filesystem, or remote reads.

## Inputs and projection

- Use the exact three publisher-train seals from stage 1. For every admitted physical table, call `identity_from_e641(e641, table, Ref(publisher, 'train', table.table_id), questions)`. The `table` comes from `qualify_e641.Table.parse`. Supply all its admitted source questions, including ones later ineligible for SQL or the singleton screen. `Table.aliases()` supplies the original ordered and row-permuted complete bank signatures, page identity, and normalized title. The helper applies E641's normalized text rule to source questions. Publisher/revision-qualified table IDs, English Wikipedia page IDs and titles, ordered banks, row-permuted banks, and questions are distinct namespaces.
- The primary development reservation projects all 2,716 development tables and all 8,421 question annotations from the two exact development JSONL member commitments. Use the same publisher namespace and `split='dev'`. Declare the complete development reservation independently with an exact expected table count. It includes every projected development table, not just the older winners or role subsets. Blank legitimate source metadata yields no alias. Both complete bank signatures are always required for an admitted current or complete-development table.
- Admit old publisher-test sidecars only through exact separately pinned private authorities. `wikisql_held_edge_source/reserve_held_prefix.py::load_reserved_members` authenticates the first prefix and returns a flattened set suitable for direct table-ID reservations. For previous component edges, use authenticated component rows rather than reconstructing them from the flattened set. `oracle_value_path/wikisql_three_fact_source/reserve_triad_pool.py::load_reservation` authenticates the partition and returns its complete grouped rows. Apply the registered reservations to the earlier 123, 109 and 101 visited roots and the full 384-root triad pool where the exact sidecars support those components. Represent each eligible historic member as a `Row(Ref(publisher, 'test', table_id), frozenset({table_alias(ref)}))`. All other namespaces on such a role remain `unavailable` in this phase. Do not invoke `frozen_population.verified_population` in this phase because its original transport opens test members.
- Use `HistoricalComponent(authority_sha256, members)` only for an existing, independently authenticated source component. A member can bridge even if it was neither reserved nor eligible, and all memberships under one authority must be nonoverlapping. Other historical knowledge can enter as `Role.markers`, separate typed unary exclusions when their projection is authorized. Group membership in a prompt, co-occurrence in a role list, and proximity on the page alone create no edge. An unknown provider's generic ID cannot serve as a WikiSQL table ID.

Each required role gets a `Role` with `status`, `authority_sha256`, `expected_members`, exact known `members`, `identity_coverage` for all six kinds, and closed categorical `gaps`. Complete status requires exact known cardinality, no unresolved gaps, and complete registered projections. A test table-ID sidecar is still partial because page, title, bank and question aliases remain outside this phase. Missing sidecars are represented explicitly with no direct membership assumptions. A caller supplies the separately committed list of `required_roles` to prevent quietly dropping an unresolved authority. Partial roles still exclude their verified members. The algorithm records `development_only_conditional` when all named test sidecars are unavailable and no other historical coverage is used. It never records a broader clearance.

## Output and census wiring

```python
result = audit(
    current_rows, historical_rows, historical_components, history_roles,
    required_roles=frozenset(required_history_roles),
    candidate_refs=frozenset(current_table_refs),
    lineage=verified_input_commitments,
    development_role=development_role_name,
    test_roles=frozenset(registered_old_test_roles),
)
component_by_table = {ref.table_id: component for ref, component in result.component_by_current_ref.items()}
reserved_components = result.reserved_components
```

At the source intake stage pass every current table as a candidate if no eligibility decisions have happened. The later pure singleton census uses `component_by_table` plus `reserved_components`, and performs its own exact original winner ordering only on surviving components. Passing a candidate subset changes only candidate counts and references. It leaves graph nodes and exclusion unchanged.

`result.safe` has authority commitments, per-role member and namespace coverage, count of attached components, direct versus inherited-only exclusions, retained candidate-bearing component count, pending authority status, and `owner_refs_sha256`. Serialize with `source_graph.canonical` and never copy `result.owner` into the safe result. The owner object contains references and per-component dispositions, without source text, question values, bank aliases or any outcome. Store it under owner-only custody as a separately authenticated private artifact. An unmatched component indicates no hit within the admitted named footprint. Historical limitations are independent of the source capacity floor and persist if the conditional count passes.

## Generated replay

```sh
PYTHONPATH="$checkout/scripts/replay_inputs/wikisql_structured_source" \
  python3.11 -B -W error fixture_source_graph.py
```

The fixture uses invented rows with the actual E641 parser. It tests direct versus inherited fanout through an ineligible training node, an unused member of an exact historical component, a row-permuted duplicate, an unrelated publisher ID, distinct unary markers in one historical role, partial or missing identity declarations, the sealed test-question boundary, unchanged canonical receipts after input reordering, and rejection of malformed reservations.
