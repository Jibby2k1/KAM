"""Generated E434 official-vs-exact arithmetic, Llama geometry and role custody tests."""
from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import stat
import tempfile

import qualify_e434 as e


def need_stop(fn, reason):
    try:
        fn()
    except ValueError as ex:
        assert str(ex) == reason, str(ex)
    else:
        raise AssertionError(reason)


def text(ordinal, source):
    return {"ordinal": ordinal, "kind": "text", "text": source, "zone": "pre"}


def table(ordinal, label, cells):
    cols = ["Start", "Middle", "End"]
    surface = "Units " + " ".join(f"the {label} of {c} is {v} ;" for c, v in zip(cols, cells))
    return {"ordinal": ordinal, "kind": "table", "zone": "table", "corner": "Units", "columns": cols,
            "row_label": label, "cells": cells, "author_text": surface}


def fixture_records():
    first = e.Record(0, "What was the result?", (
        text(0, "First operand 23 and reference 61."), text(1, "Second 19."), text(2, "Source filler.")),
        (0, 1), "add(23, 19)", 42, [], 0)
    tab = (text(0, "Second input is 19."), text(1, "Source filler."),
           table(2, "Units", ["Start", "Middle", "End"]), table(3, "Values", ["23", "61", "89"]))
    second = e.Record(1, "Quelle est la valeur?", tab, (0, 3), "subtract(23, 19)", 4,
                      [["Units", "Start", "Middle", "End"], ["Values", "23", "61", "89"]], 1)
    return first, second


def arithmetic(author):
    exact = {
        "add(23, 19)": 42,
        "subtract(23, 19)": 4,
        "multiply(23, 19)": 437,
        "divide(1, 3)": Fraction(33333, 100000),
        "multiply(26%, const_100)": 26,
        "add(1,237, const_m1)": 1236,
    }
    for raw, value in exact.items():
        step = e.one_step(raw, author)
        assert step and e.verified_execution(author, step, []) == value
    invalid = ("divide(11, 0)", "add(1, 2), subtract(#0, 3)", "exp(1, 2)", "add(3, 4",
               "add(1e2, 3)", "add(+13, #0)", "add(100, 0.0%) ")
    for i, raw in enumerate(invalid):
        if i == 0:
            step = e.one_step(raw, author)
            assert step and e.verified_execution(author, step, []) is None
        else:
            assert e.one_step(raw, author) is None
    assert e.rounded5(Fraction(125,1000000)) == Fraction(12,100000)
    assert e.rounded5(Fraction(135,1000000)) == Fraction(14,100000)


def lexical():
    a, extras = e.visible("Group was −$1,237.49% beside +$2,344.67% ; ($23) ; 1e2 ; .19 ; café")
    assert [v.shape for v in a] == ["−$D,DDD.DD%", "+$D,DDD.DD%", "$DD"]
    assert a[0].editable and a[0].value == -Fraction(123749, 10000)
    assert not a[2].editable and extras == {-Fraction(23), Fraction(100), Fraction(19,100)}
    assert e.changed_literal(a[0])[0] == "−$1,237.44%"
    p, extra = e.visible("Ordinary 23 and full-width ２３ with ﬁ")
    assert len(p) == 1 and extra == {Fraction(23)}
    p2, extra2 = e.visible("Ordinary 23 with ﬁ")
    assert len(p2) == 1 and not extra2


def geometry(author, tok):
    base, table_rec = fixture_records()
    matched, reason = e.qualify_row(base, author, tok)
    assert matched and reason == "qualified"
    assert matched.original.literals == ("23", "19") and matched.changed.literals == ("28", "19")
    assert (matched.base_value, matched.new_value) == (42, 47)
    assert matched.edits[1]["old_lexeme"] == "61" and matched.edits[1]["new_lexeme"] == "66"
    assert matched.chosen == (0, 1, 2) and matched.slot == 0
    tab, reason = e.qualify_row(table_rec, author, tok)
    assert tab and reason == "qualified" and tab.candidate_kind == "table" and tab.chosen == (0, 3, 1)
    assert tab.slot == 1 and (tab.base_value, tab.new_value) == (4, 9)
    for case in (matched, tab):
        widths = {len(view.ids) for view in case.views}
        assert len(widths) == 1
        assert len({len(view.raw.encode()) for view in case.views}) == 1
        for view, meta in zip(case.views[1:], case.edits):
            ref = case.views[0]
            j = meta["prompt_character_offset"]
            assert ref.raw[:j] == view.raw[:j] and ref.raw[j+1:] == view.raw[j+1:]
            a, b = meta["token_span"]
            assert ref.ids[:a] == view.ids[:a] and ref.ids[b:] == view.ids[b:]
            assert all(x != y for x, y in zip(ref.ids[a:b], view.ids[a:b]))
    colliding = replace(base, question="What is the result when reference is 28?")
    oc, reason = e.qualify_row(colliding, author, tok)
    assert not oc and reason == "edit_replacement_collides_in_visible_carrier"
    ambiguous = replace(base, question="Look at ２３ and 19 and find the result")
    oc, reason = e.qualify_row(ambiguous, author, tok)
    assert not oc and reason == "no_unique_delivered_authored_operand"
    bad_control = replace(base, candidates=(text(0, "Input 23 and reference 6159."), *base.candidates[1:]))
    oc, reason = e.qualify_row(bad_control, author, tok)
    assert not oc and reason == "no_same_lexical_shape_nonoperand"
    bad_numerical = replace(base, candidates=(text(0, "Input 5 and reference 7."), text(1, "B 10."), base.candidates[2]),
                            program="divide(10, 5)", answer=2)
    oc, reason = e.qualify_row(bad_numerical, author, tok)
    assert not oc and reason == "changed_official_and_exact_execution_mismatch_or_equal"
    bad_body = replace(base, question="Source reserved <|eot_id|> and result")
    assert e.qualify_row(bad_body, author, tok)[1] == "reserved_chat_marker_in_source"
    assert e.qualify_row(replace(base, answer=42.00001), author, tok)[1] == (
        "original_official_and_exact_arithmetic_mismatch")
    return matched, tab


def source_join():
    assert hasattr(e.common, "SITE")
    _, fixture = fixture_records()
    cs = list(fixture.candidates)
    group_sha = e.common.pool_fingerprint(cs, normalized=False)
    normalized_sha = e.common.pool_fingerprint(cs, normalized=True)
    r = {"ordinal": 0, "question": fixture.question, "candidates": cs}
    group = {"ordinal": 0, "author_id": "CAN/2001/page_1.pdf-0", "company": "CAN", "report": "CAN/2001",
             "page": "CAN/2001/page_1.pdf", "component": 0, "candidate_ids": ["text_0", "text_1", "table_0", "table_1"],
             "candidate_pool_sha256": group_sha, "normalized_candidate_pool_sha256": normalized_sha,
             "normalized_question_sha256": e.common.sha(e.common.encode(e.common.normal(fixture.question, "NFC")))}
    labels = {"ordinal": 0, "author_id": group["author_id"], "candidate_pool_sha256": group_sha,
              "gold_ordinals": [0, 3], "gold_ids": ["text_0", "table_1"],
              "program": fixture.program, "exe_ans": fixture.answer, "table": fixture.table}
    members = {"origin_component_by_test_ordinal": [0], "original_test_ordinals_for_primary": [0],
               "original_test_ordinals_stricter": [0], "unseen_structural_twins_original_ordinals": [],
               "blind_wire_sha256": "0" * 64}
    records, support = e.bind_scope([r], [group], [labels], members, 1, 4)
    assert len(records) == 1 and support == {0}
    need_stop(lambda: e.bind_scope([r], [group], [labels | {"gold_ids": ["text_0", "text_1"]}], members, 1, 4),
              "e429-exact-author-support-ids")
    bad = {"table": [["wrong"], ["Values", "23", "61", "89"]]}
    need_stop(lambda: e.bind_scope([r], [group], [labels | bad], members, 1, 4),
              "e429-author-executor-table-and-program")


def aggregate_fixture(author, tok):
    txt, tbl = fixture_records()
    panel = []
    for i in range(86):
        group = i // 2 if i < 70 else (35 + i - 70 if i < 80 else 0)
        panel.append(replace((txt, tbl)[i % 2], ordinal=i, group=group))
    clean = {i for i, r in enumerate(panel) if r.group == 0}
    counts, rows = e.capacity(panel, clean, author, tok)
    assert counts["qualified_candidates_before_component_cap"] == 86
    assert counts["selected_pairs_after_component_cap"] == 80
    assert counts["selected_conservative_e429_report_components"] == 45
    assert counts["selected_source_type_counts"] == {"table": 40, "text": 40}
    assert counts["prelocked_report_separated_sensitivity"]["selected_after_cap"] == 2
    assert len({len(x.views[0].ids) for x in rows}) <= 2
    key = b"k" * 32
    a, wires = e.release_status(counts, rows, key)
    assert a["cohort_admitted"] and a["private_wires_written"] and len(wires) == 2
    assert wires == e.writer_products(rows, key)
    a2, none2 = e.release_status(counts | {"main_pair_floor_at_least_80": False}, rows, None)
    assert not a2["cohort_admitted"] and not none2
    a3, none3 = e.release_status(counts | {"main_conservative_report_floor_at_least_45": False}, rows, key)
    assert not a3["cohort_admitted"] and not none3
    models, owner = [[json.loads(item) for item in raw.splitlines()] for raw in wires.values()]
    assert len(models) == len(owner) == 240 and all(set(row) == {"id", "input_ids"} for row in models)
    assert set(o["role"] for o in owner) == {"original", "operand", "same_row_nonoperand_sham"}
    assert {o["id"] for o in owner} == {o["id"] for o in models}
    with tempfile.TemporaryDirectory(prefix="generated-e434-owner-") as tmp:
        root = Path(tmp).resolve()
        closed, open_ = root / "closed", root / "admitted"
        e.write_output(closed, a3.copy(), none3)
        assert {x.name for x in closed.iterdir()} == {"qualification.safe.json"}
        sha = e.write_output(open_, a.copy(), wires)
        assert sha == e.common.sha((open_/"qualification.safe.json").read_bytes())
        assert stat.S_IMODE((open_/"owner-private").stat().st_mode) == 0o700
        assert stat.S_IMODE((open_/"inference-private"/"reader.jsonl").stat().st_mode) == 0o600
    return counts


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("author-code", "tokenizer", "tokenizer-config"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    author = e.author_module(args.author_code)
    tok = e.common.load_tokenizer(args.tokenizer, args.tokenizer_config)
    arithmetic(author)
    lexical()
    geometry(author, tok)
    source_join()
    counts = aggregate_fixture(author, tok)
    print(e.common.encode({"study": e.STUDY, "generated_only": True, "no_native_data_or_models": True,
                           "official_executor_and_independent_exact_step_check": True,
                           "single_digit_role_collision_and_ambiguous_alias_fixture": True,
                           "same_prose_or_table_row_and_full_bpe_invariance": True,
                           "official_key_join_and_wrong_gold_rejected": True,
                           "positive_and_below_floor_separate_writer_fixtures": True,
                           "exact_generated_floor_counts": counts}).decode().strip())


if __name__ == "__main__":
    main()
