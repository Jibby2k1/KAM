#!/usr/bin/env python3
"""A fixed-winner WikiSQL development source census using the original E641 evaluator."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


STUDY = "kam-wikisql-e641-native-singleton-literal-pair-source-v1"
FLOOR = 24
STEPS = ("e641_selected_components", "one_typed_literal", "distinct_singleton_rows",
         "equality_filters", "changed_filter_necessary", "nonempty_distinct_outputs", "unambiguous_question_literal",
         "neither_answer_echoes_in_either_question", "unique_select_column_answers")
_SLOT = object()


def require(condition, reason):
    if not condition:
        raise ValueError(f"wikisql-literal-pair-{reason}")


@dataclass(frozen=True)
class OriginalPair:
    table: object
    first: object
    second: object
    parent_summary: dict
    priority: tuple


@dataclass(frozen=True)
class NativeQuestion:
    raw: str
    structured: tuple


def replay_winners(e641, directory, lock):
    """Tap the original verified candidates, in the original census, using its original ranking."""
    tracked, components = {}, []
    pair_total = 0
    components_type, paired = e641.Components, e641.paired

    def capture_components(table_ids):
        graph = components_type(table_ids)
        components.append(graph)
        return graph

    def capture_pair(table, first, second):
        nonlocal pair_total
        candidate = paired(table, first, second)
        if candidate is not None:
            pair_total += 1
            require(len(components) == 1, "original-component-graph")
            root = components[0].root(table.table_id)
            priority = (not candidate["strong"], e641.digest(("kam-e641-pair-v1", table.table_id,
                                                               first.question, second.question)))
            if root not in tracked or priority < tracked[root].priority:
                tracked[root] = OriginalPair(table, first, second, dict(candidate), priority)
        return candidate

    # This owner process is single-threaded. The hooks collect in-memory evidence from the exact E641 run.
    with patch.object(e641, "Components", capture_components), patch.object(e641, "paired", capture_pair):
        baseline = e641.census(directory, lock)
    counts = baseline["counts"]
    require(pair_total == counts.get("eligible_combinatorial_pairs", 0)
            and len(tracked) == counts["selected_strict"], "fixed-winner-roster")
    for field in ("strong", "one_literal_shape", "unique_exclusive_values_outside_target"):
        require(sum(pair.parent_summary[field] for pair in tracked.values()) == counts.get("selected_" + field, 0),
                "fixed-winner-marginal-parity")
    arities = Counter("/".join(map(str, pair.parent_summary["result_cells"])) for pair in tracked.values())
    require(dict(arities) == baseline["selected_pair_output_arity"], "fixed-winner-arity-parity")
    return baseline, tracked


def load_original_questions(e641, directory, lock, winners):
    """Keep the first publisher surface for each already selected canonical source question."""
    expected = {(pair.table.table_id, item.question): (pair.table, item.program)
                for pair in winners.values() for item in (pair.first, pair.second)}
    questions = {}
    for raw in e641.json_lines(directory / "dev.jsonl", lock["row_max_bytes"]):
        question = raw["question"]
        key = raw["table_id"], e641.text_key(question)
        if key in expected and key not in questions:
            table, program = expected[key]
            structured = e641.structured(raw["sql"], table)
            require(e641.supported_program(structured, table) == program, "raw-question-program-rejoin")
            questions[key] = NativeQuestion(question, structured)
    require(set(questions) == set(expected), "raw-question-roster")
    return questions


def tokenize(e641, text):
    """Apply the old exact text normalization and split only at whitespace, retaining punctuation."""
    return tuple(e641.text_key(text).split())


def occurrences(haystack, needle):
    if not needle:
        return ()
    width = len(needle)
    return tuple((start, start + width) for start in range(len(haystack) - width + 1)
                 if haystack[start:start + width] == needle)


def changed_index(pair):
    a, b = pair.first.program.predicates, pair.second.program.predicates
    require(tuple(part[:2] for part in a) == tuple(part[:2] for part in b), "same-predicate-shape-parent-binding")
    differs = [i for i, (left, right) in enumerate(zip(a, b, strict=True)) if left[2] != right[2]]
    require(len(differs) == 1, "one-literal-parent-binding")
    return differs[0]


def changed_filter_necessary(e641, pair, slot):
    canonical_rows = tuple(tuple(e641.comparable(cell, kind) for cell, kind in zip(row, pair.table.types, strict=True))
                           for row in pair.table.rows)
    for endpoint in (pair.first, pair.second):
        predicates = endpoint.program.predicates
        matched = e641.direct_matches(canonical_rows, predicates)
        require(matched == endpoint.result_rows, "independent-canonical-singleton-parity")
        if not matched < e641.direct_matches(canonical_rows, predicates[:slot] + predicates[slot + 1:]):
            return False
    return True


def native_question_geometry(e641, pair, questions, slot):
    endpoints = (pair.first, pair.second)
    actual = tuple(questions[pair.table.table_id, endpoint.question] for endpoint in endpoints)
    terms = tuple(endpoint.program.predicates for endpoint in endpoints)
    # Rejoin typed predicates to their source lexemes by the verified column and comparator.
    typed = tuple(group[slot] for group in terms)
    raw_terms = tuple(next(raw for raw in question.structured[2] if raw[:2] == match[:2])
                      for question, match in zip(actual, typed, strict=True))
    questions_tokens = tuple(tokenize(e641, question.raw) for question in actual)
    literal_tokens = tuple(tokenize(e641, raw[2]) for raw in raw_terms)
    matrix = tuple(tuple(occurrences(question, literal) for literal in literal_tokens) for question in questions_tokens)
    clear = all(len(matrix[side][side]) == 1 and not matrix[side][1 - side] for side in range(2))
    reasons = tuple(reason for reason, bad in (
        ("own_literal_missing", any(not matrix[side][side] for side in range(2))),
        ("own_literal_multiple", any(len(matrix[side][side]) > 1 for side in range(2))),
        ("sibling_literal_visible", any(matrix[side][1 - side] for side in range(2))),
    ) if bad)
    shells = []
    if clear:
        for side, words in enumerate(questions_tokens):
            start, stop = matrix[side][side][0]
            shells.append(words[:start] + (_SLOT,) + words[stop:])
    return clear, bool(shells and shells[0] == shells[1]), reasons, questions_tokens


def answer_cells(pair):
    rows = pair.table.rows
    selected = pair.first.program.column
    # The parent evaluator has already checked exact, distinct coordinate parity for both rows.
    target_rows = tuple(next(iter(item.result_rows)) for item in (pair.first, pair.second))
    return tuple(rows[index][selected] for index in target_rows)


def answer_tiers(e641, pair, outputs, q_tokens):
    rows = pair.table.rows
    selected = pair.first.program.column
    answer_surfaces = tuple(tokenize(e641, e641.printable(value)) for value in outputs)
    echoes = tuple(any(bool(occurrences(tokens, answer)) for answer in answer_surfaces) for tokens in q_tokens)
    keys = tuple(e641.collision_value(value) for value in outputs)
    column_counts = Counter(e641.collision_value(row[selected]) for row in rows)
    unique = all(column_counts[answer] == 1 for answer in keys)
    require(unique == pair.parent_summary["unique_exclusive_values_outside_target"], "parent-answer-uniqueness-parity")
    whole_counts = Counter(e641.collision_value(value) for row in rows for value in row if value is not None)
    return echoes, unique, all(whole_counts[answer] == 1 for answer in keys)


def characterize(e641, winners, questions):
    counts = Counter(dict.fromkeys(STEPS, 0))
    stops, lexical_failures, sensitivities = Counter(), Counter(), Counter()
    for pair in winners.values():
        parent = pair.parent_summary
        counts[STEPS[0]] += 1
        if not parent["one_literal_shape"]:
            stops["not_one_typed_literal"] += 1
            continue
        counts[STEPS[1]] += 1
        if parent["result_cells"] != (1, 1) or pair.first.result_rows == pair.second.result_rows:
            stops["not_distinct_singleton_rows"] += 1
            continue
        counts[STEPS[2]] += 1
        if any(op != 0 for _, op, _ in pair.first.program.predicates):
            stops["non_equality_filter"] += 1
            continue
        counts[STEPS[3]] += 1
        slot = changed_index(pair)
        if not changed_filter_necessary(e641, pair, slot):
            stops["changed_filter_redundant"] += 1
            continue
        counts[STEPS[4]] += 1
        outputs = answer_cells(pair)
        if not all(e641.text_key(e641.printable(value)) for value in outputs):
            stops["empty_or_equal_output"] += 1
            continue
        require(e641.collision_value(outputs[0]) != e641.collision_value(outputs[1]), "parent-answer-distinctness-parity")
        counts[STEPS[5]] += 1
        clear, same_shell, reasons, question_tokens = native_question_geometry(e641, pair, questions, slot)
        if not clear:
            stops["literal_grounding"] += 1
            lexical_failures.update(reasons)
            continue
        counts[STEPS[6]] += 1
        echoes, select_unique, whole_unique = answer_tiers(e641, pair, outputs, question_tokens)
        if any(echoes):
            stops["answer_echo"] += 1
            lexical_failures["both_questions_echo_at_least_one_answer"] += int(all(echoes))
            continue
        counts[STEPS[7]] += 1
        if not select_unique:
            stops["nonunique_answer_in_select_column"] += 1
            continue
        counts[STEPS[8]] += 1
        sensitivities["identical_question_token_shell"] += int(same_shell)
        sensitivities["unique_answer_across_all_displayed_table_cells"] += int(whole_unique)
        sensitivities["both_shell_and_whole_table_uniqueness"] += int(same_shell and whole_unique)
    count = counts[STEPS[-1]]
    require(sum(stops.values()) + count == counts[STEPS[0]], "first-stop-accounting")
    criteria = ("not_one_typed_literal", "not_distinct_singleton_rows", "non_equality_filter", "changed_filter_redundant",
                "empty_or_equal_output", "literal_grounding", "answer_echo", "nonunique_answer_in_select_column")
    diagnostic_reasons = ("own_literal_missing", "own_literal_multiple", "sibling_literal_visible",
                          "both_questions_echo_at_least_one_answer")
    sensitivity_names = ("identical_question_token_shell", "unique_answer_across_all_displayed_table_cells",
                         "both_shell_and_whole_table_uniqueness")
    return {"nested_fixed_winner_counts": dict(counts), "first_stop_counts": {k: stops[k] for k in criteria},
            "literal_and_echo_diagnostics": {k: lexical_failures[k] for k in diagnostic_reasons},
            "stricter_sensitivities_among_primary_passes": {k: sensitivities[k] for k in sensitivity_names},
            "engineering_design_source_floor": FLOOR, "engineering_design_count_pass": count >= FLOOR}


def audit_archive(e641, archive, lock, parent_receipt):
    """Replay the original bounded archive exhaustively on the closed development role only."""
    with TemporaryDirectory(prefix="kam-wikisql-native-literal-pair-") as temporary:
        directory = Path(temporary)
        traversal = e641.verified_member_stream(archive, directory, lock)
        parent, chosen = replay_winners(e641, directory, lock)
        require(traversal == parent_receipt["transport"]
                and all(parent[key] == parent_receipt[key] for key in ("passed", "counts", "endpoint_stop_reasons",
                                                                     "selected_pair_output_arity")),
                "full-e641-parent-receipt-parity")
        questions = load_original_questions(e641, directory, lock, chosen)
        result = characterize(e641, chosen, questions)
    return {"study": STUDY, "source_role": "publisher_development", "original_e641_exact_replay": True,
            "fixed_original_winners_only": True, "candidate_or_role_issued": False, "model_executed": False,
            "tokenizer_or_prompt_geometry_checked": False, "named_history_independence_claimed": False,
            "publisher_train_or_test_opened": False, **result}
