"""Count fixed-priority WikiSQL singleton components on already admitted inputs."""

from collections import Counter, defaultdict
from itertools import combinations
import sqlite3

import literal_pairs
import qualify_e641 as e641


STUDY = "kam-wikisql-publisher-train-fixed-winner-singleton-census-v1"
FLOOR = 48
OLD_FLAGS = ("strong", "one_literal_shape", "unique_exclusive_values_outside_target",
             "pair_complete_at_5_possible")
OLD_COUNTS = ("shared_result_cells", "matched_filter_cells", "background_selected_column_cells", "full_bank_cells")


def _admit_rows(raw_tables, raw_queries):
    tables = {}
    for raw in raw_tables:
        table = e641.Table.parse(raw)
        e641.require(table.table_id not in tables, "duplicate-release-table-id")
        tables[table.table_id] = table
    e641.require(tables, "empty-table-member")
    questions = defaultdict(lambda: defaultdict(set))
    first_surfaces = {}
    total = 0
    for item in raw_queries:
        table_id, question = item.get("table_id"), item.get("question")
        normalized = e641.text_key(question) if type(question) is str else ""
        e641.require(type(table_id) is str and table_id in tables and bool(normalized),
                     "malformed-question-or-table-join")
        structured = e641.structured(item.get("sql"), tables[table_id])
        questions[table_id][normalized].add(structured)
        first_surfaces.setdefault((table_id, normalized), literal_pairs.NativeQuestion(question, structured))
        total += 1
    return tables, questions, first_surfaces, total


def _admit_components(tables, component_by_table, reserved_components, unresolved_components):
    e641.require(type(component_by_table) is dict and set(component_by_table) == set(tables)
                 and all(type(root) is str and bool(root) for root in component_by_table.values()),
                 "complete-current-component-map-required")
    e641.require(not isinstance(reserved_components, str) and not isinstance(unresolved_components, str),
                 "component flags must be sets of opaque roots")
    reserved, unresolved = frozenset(reserved_components), frozenset(unresolved_components)
    e641.require(all(type(root) is str and bool(root) for root in reserved | unresolved),
                 "malformed-component-flags")
    return reserved, unresolved


def _verified_endpoints(connection, table, question_groups, names, name_counts, rejects, counts):
    endpoints = []
    geometry = None
    for question, aliases in sorted(question_groups.items()):
        if len(aliases) != 1:
            rejects["conflicting-normalized-question"] += 1
            continue
        try:
            program = e641.supported_program(next(iter(aliases)), table)
            if geometry is None:
                name = e641.safe_table_name(table.table_id)
                e641.require(name_counts[name] == 1 and name not in names, "duplicate-author-sqlite-name")
                names.add(name)
                try:
                    geometry = e641.reconcile(connection, table)
                    counts["sqlite_complete_table_parity"] += 1
                except e641.Unqualified as failure:
                    counts["sqlite_table_unqualified"] += 1
                    rejects["table-" + str(failure)] += 1
                    break
                except sqlite3.Error:
                    counts["sqlite_table_unqualified"] += 1
                    rejects["table-sqlite-read"] += 1
                    break
            result = e641.execute(connection, table, geometry, program)
            endpoints.append(e641.Endpoint(question, program, result))
            counts["verified_endpoints"] += 1
        except e641.Unqualified as failure:
            rejects[str(failure)] += 1
    return endpoints


def _select_winners(connection, tables, questions, component_by_table, excluded):
    name_counts = Counter(
        name for table_id in tables if e641.SQL_IDENTIFIER.fullmatch(
            name := table_id if table_id.startswith("table") else "table_" + table_id.replace("-", "_"))
    )
    names, winners = set(), {}
    counts = Counter(dict.fromkeys(("sqlite_complete_table_parity", "sqlite_table_unqualified", "verified_endpoints",
                                    "physical_pairs_considered", "eligible_combinatorial_pairs",
                                    "eligible_combinatorial_strong"), 0))
    rejects = Counter()
    for table_id, question_groups in sorted(questions.items()):
        component = component_by_table[table_id]
        if component in excluded:
            continue
        table = tables[table_id]
        endpoints = _verified_endpoints(connection, table, question_groups, names, name_counts, rejects, counts)
        for first, second in combinations(endpoints, 2):
            counts["physical_pairs_considered"] += 1
            candidate = e641.paired(table, first, second)
            if candidate is None:
                continue
            counts["eligible_combinatorial_pairs"] += 1
            counts["eligible_combinatorial_strong"] += int(candidate["strong"])
            priority = (not candidate["strong"], e641.digest(("kam-e641-pair-v1", table_id,
                                                               first.question, second.question)))
            if component not in winners or priority < winners[component].priority:
                winners[component] = literal_pairs.OriginalPair(table, first, second, dict(candidate), priority)
    arities = Counter()
    counts["selected_strict"] = len(winners)
    for key in (*OLD_FLAGS, *OLD_COUNTS):
        counts["selected_" + key] = sum(int(pair.parent_summary[key]) for pair in winners.values())
    for pair in winners.values():
        arities["/".join(map(str, pair.parent_summary["result_cells"]))] += 1
    e641.require(sum(arities.values()) == counts["selected_strict"] <= counts["eligible_combinatorial_pairs"],
                 "fixed-winner-arity-accounting")
    return winners, dict(counts), dict(sorted(rejects.items())), dict(sorted(arities.items()))


def _rejoin_winners(winners, first_surfaces):
    chosen = {}
    for pair in winners.values():
        for endpoint in (pair.first, pair.second):
            key = pair.table.table_id, endpoint.question
            original = first_surfaces[key]
            e641.require(e641.supported_program(original.structured, pair.table) == endpoint.program,
                         "raw-question-program-rejoin")
            chosen[key] = original
    return chosen


def _attrition(winners, selected_questions):
    summary = literal_pairs.characterize(e641, winners, selected_questions)
    nested = summary["nested_fixed_winner_counts"]
    count = nested[literal_pairs.STEPS[-1]]
    e641.require(nested[literal_pairs.STEPS[0]] == len(winners)
                 and sum(summary["first_stop_counts"].values()) + count == len(winners)
                 and all(nested[a] >= nested[b] for a, b in zip(literal_pairs.STEPS, literal_pairs.STEPS[1:])),
                 "singleton-screen-denominator")
    summary.pop("engineering_design_source_floor")
    summary.pop("engineering_design_count_pass")
    return count, summary


def census(raw_tables, raw_queries, connection, component_by_table, *, reserved_components, unresolved_components=()):
    """Return source-safe counts from source rows and graph inputs authenticated by the caller.

    The connection is supplied by custody code with immutable read-only SQLite settings.
    The component map covers all current physical tables, including those without questions.
    A flag on any historical member is represented as an exclusion of its final root.
    """
    e641.require(connection.execute("PRAGMA query_only").fetchone() == (1,)
                 and connection.execute("PRAGMA trusted_schema").fetchone() == (0,),
                 "original-read-only-sqlite-settings-required")
    tables, questions, first_surfaces, total = _admit_rows(raw_tables, raw_queries)
    reserved, unresolved = _admit_components(tables, component_by_table, reserved_components, unresolved_components)
    roots = set(component_by_table.values())
    excluded = reserved | unresolved
    eligible = roots - excluded
    question_components = {component_by_table[table_id] for table_id in questions}
    winners, old_counts, stops, arities = _select_winners(connection, tables, questions, component_by_table, excluded)
    e641.require(set(winners) <= eligible, "registered-reservation-propagation")
    count, nested = _attrition(winners, _rejoin_winners(winners, first_surfaces))
    return {
        "study": STUDY,
        "source_role": "publisher_train",
        "status": "source-capacity-pass" if count >= FLOOR else "source-capacity-miss",
        "registered_source_floor": FLOOR,
        "verified_primary_complete_components": count,
        "admitted_current_source_counts": {
            "physical_tables": len(tables), "question_rows": total,
            "unique_normalized_question_table_joins": sum(map(len, questions.values())),
            "tables_with_questions": len(questions), "conservative_components": len(roots),
            "components_with_questions": len(question_components), "components_reserved": len(roots & reserved),
            "components_unresolved": len(roots & unresolved),
            "components_with_both_reservation_and_unresolved_flags": len(roots & reserved & unresolved),
            "components_eligible": len(eligible), "eligible_components_with_questions": len(eligible & question_components),
            "eligible_tables_with_questions": sum(component_by_table[table_id] in eligible for table_id in questions),
        },
        "reapplied_e641_verified_ordering": True,
        "fixed_winner_selected_before_singleton_screen": True,
        "e641_ordering_baseline": {"counts": old_counts, "endpoint_stop_reasons": stops,
                                   "selected_pair_output_arity": arities},
        **nested,
        "candidate_or_role_issued": False,
        "model_executed": False,
        "tokenizer_or_prompt_geometry_checked": False,
        "global_historical_independence_claimed": False,
        "source_rows_or_identifiers_exported": False,
    }
