"""Independent generated-only checks of the frozen E425 source stage."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import stat
import tempfile

import jinja2
import numpy as np

import qualify_e425 as e


def check_stop(function, reason):
    try:
        function()
    except e.Stop as exc:
        assert str(exc) == reason, str(exc)
    else:
        raise AssertionError(reason)


def encode_arrays(**arrays):
    b = BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def declared_envelopes():
    d = "d" * 64
    selection = dict.fromkeys(e.E424_SELECTION_FIELDS)
    selection.update(study=e.E424_STUDY, protocol_sha256=e.E424_PROTOCOL, stage_sha256=d,
                     native_dev_opened=False, device_type="cuda")
    rank = dict.fromkeys(e.E424_RANK_FIELDS)
    rank.update(study=e.E424_STUDY, protocol_sha256=e.E424_PROTOCOL, stage_sha256=d,
                native_gold_opened=False, selection_sha256=d, blind_input_sha256=e.WIRE,
                source_safe_sha256=e.SOURCE, encoding_receipt_sha256=e.DEV_FEATURE,
                token_receipt_sha256=e.DEV_TOKENS, rows=e.ROWS, candidates=e.CANDIDATES,
                arms=e.E424_ARMS, ranking_sha256=d, features_sha256=d, tokens_sha256=d)
    return rank, selection, d


def rank_fixtures():
    scores = np.array([[2, 3, 3, -1, 0, -0., 0, -1], [-1, 4, 2, 3, 8, 8, 8, 8]], dtype=np.float32)
    offsets = np.asarray([0, 4, 8], dtype=np.int64)
    # Independent stable ordering with Python tuple comparison and explicit hand-checked outcome.
    ranks = np.asarray([[i for a, b in zip(offsets[:-1], offsets[1:], strict=True)
                         for i in sorted(range(b - a), key=lambda i: (-row[a + i], i))]
                        for row in scores], dtype=np.int32)
    assert ranks[0].tolist() == [1, 2, 0, 3, 0, 1, 2, 3]
    binary = {"scores": scores, "candidate_indptr": offsets, "ranked_ordinals": ranks}
    assert e.load_rank(encode_arrays(**binary), 2, 8, 2)[1] == [(1, 2, 0), (0, 1, 2)]
    invalid = ranks.copy()
    invalid[0, 0:2] = [2, 1]
    check_stop(lambda: e.load_rank(encode_arrays(**(binary | {"ranked_ordinals": invalid})), 2, 8, 2),
               "rank-stable-tie-replay")
    bad = scores.copy()
    bad[0, 0] = np.nan
    check_stop(lambda: e.load_rank(encode_arrays(**(binary | {"scores": bad})), 2, 8, 2),
               "rank-numeric-geometry")
    rank, selection, d = declared_envelopes()
    e.authenticate_e424(rank, selection, d, d)
    check_stop(lambda: e.authenticate_e424(rank, selection, "e" * 64, d), "e424-rank-upstream-binding")
    check_stop(lambda: e.authenticate_e424(rank, selection, d, "f" * 64), "e424-envelope-identity")
    check_stop(lambda: e.authenticate_e424(rank | {"native_gold_opened": True}, selection, d, d),
               "e424-rank-upstream-binding")
    check_stop(lambda: e.decode(b'{"a":1,"a":2}'), "duplicate-json-field")


def table(ordinal, label, values, *, corner="Units", columns=("FY 2020",)):
    values, columns = list(values), list(columns)
    author_text = " ".join([corner, *[f"the {label} of {name} is {value} ;"
                                     for name, value in zip(columns, values)]]).strip()
    return dict(ordinal=ordinal, kind="table", zone="table", corner=corner, columns=columns,
                row_label=label, cells=values, author_text=author_text)


def candidates(values):
    out = [dict(ordinal=i, kind="text", zone="pre", text=t) for i, t in enumerate(values)]
    for label, cells in (("Units", ("FY 2020",)), ("Cash", ("$1,200.00",)), ("Debt", ("1,300.00",))):
        out.append(table(len(out), label, cells))
    return out


def generated_twins(count=1):
    stock = candidates(["v 111", "v 222", "v 333", "v 444", "v 555", "v 666", "v 777"])
    rows, pairs = [], []
    for i in range(count):
        rows.extend([e.Record("What was income?", stock, frozenset({0}), (2, 3, 4), i % 30, f"fixed{i}"),
                     e.Record("What were expenses?", stock, frozenset({1}), (4, 5, 6), i % 30, f"fixed{i}")])
        pairs.append((2 * i, 2 * i + 1))
    return rows, pairs


def source_fixtures():
    rows, pairs = generated_twins()
    blind, group, ordinal = [], [], []
    offset, offset_c = [0], 0
    for i, r in enumerate(rows):
        source = {"ordinal": i, "question": r.question, "candidates": r.candidates}
        blind.append(e.encode(source))
        ordinal.append({"ordinal": i, "support_ordinals": sorted(r.own)})
        group.append(e.encode(dict(ordinal=i, author_id=f"C/2012/page_4.pdf-{i}", company="C", report="C/2012",
            page="C/2012/page_4.pdf", component=0, candidate_ids=[*(f"text_{j}" for j in range(7)),
            "table_0", "table_1", "table_2"],
            candidate_pool_sha256=e.pool_fingerprint(r.candidates, normalized=False),
            normalized_candidate_pool_sha256=e.pool_fingerprint(r.candidates, normalized=True),
            normalized_question_sha256=e.sha(e.encode(r.question.casefold())))))
        offset_c += len(r.candidates)
        offset.append(offset_c)
    raw, ledger = b"".join(blind), b"".join(group)
    addr = {"rows": ordinal, "structural_twin_ordinal_pairs": pairs, "blind_wire_sha256": e.sha(raw)}
    source = {"census": {"questions": 2, "ordered_candidate_instances": offset_c,
                         "native_twins": {"greedy_disjoint_pairs": 1}, "groups": {"strict_report_components": 1}}}
    reconstructed, p = e.load_projection(raw, ledger, addr, source, offset, [r.top for r in rows])
    assert [r.own for r in reconstructed] == [r.own for r in rows] and p == pairs
    check_stop(lambda: e.load_projection(raw, ledger, addr | {"blind_wire_sha256": "e" * 64},
                                         source, offset, [r.top for r in rows]), "ordinal-key-binding")
    bad_group = group[:]
    changed = e.decode(group[1])
    changed["candidate_ids"] = changed["candidate_ids"][::-1]
    bad_group[1] = e.encode(changed)
    check_stop(lambda: e.load_projection(raw, b"".join(bad_group), addr, source, offset,
                                         [r.top for r in rows]), "projection-ledger-parity")
    candidate = rows[0].candidates[-1]
    assert e.signature(candidate).numbers == e.numeric("1300")  # Shared 2020 is header, not this row's cell.
    assert e.numeric(" ＄１,２００.００ ") == e.numeric("−1,200.000") == e.numeric("(1200)")
    assert e.numeric("50%") & e.numeric(".500")
    debt = e.signature(dict(kind="text", text="measure DEBT outstanding"))
    case = e.signature(dict(kind="text", text="measure debtors outstanding"))
    assert e.overlaps(e.signature(candidate), debt) and not e.overlaps(e.signature(candidate), case)


def render_fixtures(tokenizer, config):
    vals = ['text with "quotes" and \nline', 'é\u2028👩🏾‍🔬', "plain"]
    q = "Line 1\nLine 2"
    rendered = e.renderer(tokenizer, q, vals)
    # Independent exact configuration rendering with real publisher Jinja rather than our offsets.
    template = jinja2.Environment().from_string(json.loads(config.read_text())["chat_template"])
    message = rendered.raw.removeprefix(e.USER).removesuffix(e.ASSISTANT)
    expected = template.render(messages=[{"role": "user", "content": message}],
                               bos_token="<|begin_of_text|>", add_generation_prompt=True)
    assert rendered.raw == expected
    assert tokenizer.encode(expected, add_special_tokens=False).ids == list(rendered.ids)
    lines = message.splitlines()
    starts = [lines.index(f"Evidence slot {i}") for i in (1, 2, 3)]
    assert len(starts) == 3 and [json.loads(lines[i + 1]) for i in starts] == vals
    assert json.loads(lines[lines.index("Question") + 1]) == q
    for (c, d), (a, b) in zip(rendered.chars, rendered.tokens, strict=True):
        assert tokenizer.decode(list(rendered.ids[a:b]), skip_special_tokens=False) == rendered.raw[c:d]
    one = e.renderer(tokenizer, "Fixed question", ["v 111", "v 333", "v 444"])
    two = e.renderer(tokenizer, "Fixed question", ["v 222", "v 333", "v 444"])
    assert e.match_geometry(one, two, [0])
    changed_ids = list(two.ids)
    changed_ids[0] += 1
    assert not e.match_geometry(one, replace(two, ids=tuple(changed_ids)), [0])
    # With actual Llama BPE, the closing quote and two LF can be one token.
    # The registered whole-frame spans include it. A content-only span would cross it.
    punctuation = e.renderer(tokenizer, "Fixed question", ["v 111.", "v 333", "v 444"])
    enc = tokenizer.encode(punctuation.raw, add_special_tokens=False)
    right_naked = punctuation.chars[0][1] - 3
    assert any(l < right_naked < r for l, r in enc.offsets)
    wrong = e.renderer(tokenizer, "Fixed question", ["long unrelated polynomial text", "v 333", "v 444"])
    assert len(wrong.ids) != len(one.ids) and not e.match_geometry(one, wrong, [0])
    check_stop(lambda: e.renderer(tokenizer, "Fixed question", ["v 111", "<|eot_id|>", "v 444"]),
               "reserved-source-marker")


def panel_fixtures(tokenizer):
    rows, pairs = generated_twins()
    counts, matched = e.qualify(rows, pairs, tokenizer)
    assert counts["qualified_disjoint_pairs"] == counts["qualified_report_components"] == 1
    assert counts["qualified_exact_factual_control_pairs"] == 1 and not counts["pair_floor_passed"]
    _, (a, b, group, first, second) = counts, matched[0]
    assert (a, b, group) == (0, 1, 0)
    assert first.changed == second.changed == (0,)
    assert first.oracle == (0, 3, 4) and first.sham == (1, 3, 4)
    assert second.oracle == (1, 5, 6) and second.sham == (0, 5, 6)

    # Two source supports with one shared retained row preserve its physical slot.
    multi = [replace(rows[0], own=frozenset({0, 2, 3}), top=(0, 4, 5)),
             replace(rows[1], own=frozenset({0, 1, 6}), top=(0, 4, 5))]
    mc, mm = e.qualify(multi, pairs, tokenizer)
    assert mc["qualified_endpoint_replacement_count"] == {2: 2}
    assert mm[0][4].changed == (1, 2) and mm[0][4].oracle[0] == mm[0][4].sham[0] == 0
    numeric = candidates(["v 120", "same $120.00", "v 333", "v 444", "v 555", "v 666", "v 777"])
    collisions = [replace(row, candidates=numeric) for row in rows]
    cc, cm = e.qualify(collisions, pairs, tokenizer)
    assert not cm and cc["both_miss_endpoint_census"] == {"visible_literal_or_row_label_veto": 2}
    long = candidates(["v 111", "ridiculously longer hypothetical note", "v 333",
                       "v 444", "v 555", "v 666", "v 777"])
    lengths = [replace(row, candidates=long) for row in rows]
    lc, lm = e.qualify(lengths, pairs, tokenizer)
    assert not lm and lc["both_miss_endpoint_census"] == {"exact_token_geometry_miss": 2}
    dup = candidates(["v 111", "   V 222  ", "v 222", "v 444", "v 555", "v 666", "v 777"])
    dd, _ = e.qualify([replace(r, candidates=dup) for r in rows], pairs, tokenizer)
    assert dd["both_miss_endpoint_census"]["visible_literal_or_row_label_veto"] == 1
    absent, missing = e.qualify(rows, [], tokenizer)
    assert not missing and absent["qualified_disjoint_pairs"] == 0
    qc, _ = e.qualify([replace(rows[0], top=(0, 3, 4)), rows[1]], pairs, tokenizer)
    sc, _ = e.qualify([replace(rows[0], top=(3, 4)), rows[1]], pairs, tokenizer)
    assert qc["cosine_anchor_pair_census"]["one_complete"] == 1
    assert sc["cosine_anchor_pair_census"]["short"] == 1
    check_stop(lambda: e.qualify(rows, [pairs[0], pairs[0]], tokenizer), "twin-disjoint-roster")
    # Table header dates are shared, while native row labels and cells differ.
    tv = candidates(["v 111", "v 222", "v 333", "v 444", "v 555", "v 666", "v 777"])
    table_only = [replace(row, candidates=tv, own=frozenset({8 + i})) for i, row in enumerate(rows)]
    tc, tm = e.qualify(table_only, pairs, tokenizer)
    assert tc["qualified_disjoint_pairs"] == 1 and not tm[0][3].matched_control
    # Pair roster demands matching text/table roles rather than creating an ad hoc sham.
    check_stop(lambda: e.qualify([table_only[0], rows[1]], pairs, tokenizer), "twin-support-geometry")

    fail_safe, fail_wires = e.make_result(counts, matched, {"fixture": True}, b"a" * 32)
    assert fail_wires is None and fail_safe["status"] == "stopped_below_matched_pair_or_component_floor"
    pass_counts, pass_matches = e.qualify(*generated_twins(40), tokenizer)
    assert (pass_counts["qualified_disjoint_pairs"], pass_counts["qualified_report_components"]) == (40, 30)
    key = b"a" * 32
    ok_safe, wires = e.make_result(pass_counts, pass_matches, {"fixture": True}, key)
    assert ok_safe["status"] == "qualified" and ok_safe["private_wire_written"]
    assert wires == e.wire_bytes(pass_matches, key)
    wrong_key = e.wire_bytes(pass_matches, b"b" * 32)
    assert wrong_key[0] != wires[0]
    model, fact, owner = ([json.loads(line) for line in raw.splitlines()] for raw in wires)
    assert (len(model), len(fact), len(owner)) == (160, 80, 240)
    assert all(set(x) == {"id", "input_ids"} for x in model + fact)
    owner_by_id = {row["id"]: row for row in owner}
    assert len(owner_by_id) == len(model + fact)
    assert {owner_by_id[row["id"]]["role"] for row in model} == {"oracle", "sham"}
    assert set(owner_by_id[row["id"]]["role"] for row in fact) == {"factual"}
    for row in owner:
        assert len(row["visible_slot_ordinals"]) == 3 and "input_ids" not in row and "text" not in row
    with tempfile.TemporaryDirectory(prefix="finqa-e425-generated-") as out:
        root = Path(out).resolve()
        safe_path, private = root / "counts", root / "qualified"
        e.owner_output(safe_path, fail_safe, fail_wires)
        assert {p.name for p in safe_path.iterdir()} == {"qualification.safe.json"}
        safe_hash = e.owner_output(private, ok_safe, wires)
        rel = private / "qualification.safe.json"
        assert safe_hash == e.sha(rel.read_bytes())
        assert stat.S_IMODE((private / "inference-private").stat().st_mode) == 0o700
        assert stat.S_IMODE((private / "owner-schedule-private" / "role-join.jsonl").stat().st_mode) == 0o600
        check_stop(lambda: e.owner_output(safe_path, fail_safe, fail_wires), "output-must-be-fresh")
        p = safe_path / "qualification.safe.json"
        check_stop(lambda: e.read(p, "a" * 64, 128 * 1024, private=True), "input-digest")
        link = root / "alias.json"
        link.symlink_to(p)
        try:
            e.read(link, None, 128 * 1024, private=True)
        except OSError:
            pass
        else:
            raise AssertionError("private symlink accepted")
    return pass_counts


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-config", required=True, type=Path)
    args = parser.parse_args()
    tok = e.load_tokenizer(args.tokenizer, args.tokenizer_config)
    rank_fixtures()
    source_fixtures()
    render_fixtures(tok, args.tokenizer_config)
    census = panel_fixtures(tok)
    print(e.encode({"study": e.STUDY, "tested_pinned_real_tokenizer_sha256": e.TOKENIZER,
                    "generated_only": True, "source_projection_fixture": True,
                    "rank_tie_and_pin_fixtures": True, "signed_numeric_and_label_veto_fixtures": True,
                    "independent_publisher_jinja_template_parity": True,
                    "quote_roundtrip_unicode_and_bpe_boundary": True,
                    "two_slot_fixed_retained_fixture": True, "exact_floor_generated_panel": census,
                    "zero_cohort_count_only_and_owner_wire_together": True,
                    "no_native_source_or_evaluation": True}).decode().strip())


if __name__ == "__main__":
    main()
