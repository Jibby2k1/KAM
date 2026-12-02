"""Generated archive, graph, orientation and malformed-source canaries."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import qualify_e224 as source


HERE = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def sample(qid, sentence, option1, option2, choice="1"):
    return {"qID": qid, "sentence": sentence, "option1": option1, "option2": option2, "answer": choice}


def zip_fixture(cfg, phases, extras=None):
    content = BytesIO()
    with ZipFile(content, "w", ZIP_DEFLATED) as z:
        for phase, spec in cfg["members"].items():
            z.writestr(spec["data"], b"".join(map(source.canonical, phases[phase])))
            # If either this invalid gold or an invalid test member is opened,
            # the mocked allowlist below raises rather than letting it pass.
            z.writestr(spec["scorer_labels"], b"\x00not a label")
        z.writestr("winogrande_1.1/test.jsonl", b"\xff")
        z.writestr("winogrande_1.1/sample-submissions-labels.lst", b"\xff")
        for name, data in (extras or {}).items():
            z.writestr(name, data)
    return content.getvalue()


def brute_audit(keys, rows, selected, components, window=4):
    report = dict.fromkeys(("within_calibration_pool_pairs", "within_held_pairs", "cross_pool_pairs",
                            "cross_registered_distinct_components", "cross_selected_calibration_pairs"), 0)
    for i, j in combinations(range(len(rows)), 2):
        a, b = keys[i], keys[j]
        l, r = a.contrast_window_tokens, b.contrast_window_tokens
        if len(l) != len(r) or a.blank_index != b.blank_index:
            continue
        different = [p for p in range(len(l)) if l[p] != r[p]]
        if len(different) != 1 or abs(different[0] - a.blank_index) <= window:
            continue
        if rows[i].role == rows[j].role:
            report["within_held_pairs" if rows[i].role == "held" else "within_calibration_pool_pairs"] += 1
        else:
            report["cross_pool_pairs"] += 1
            report["cross_registered_distinct_components"] += components[i] != components[j]
            report["cross_selected_calibration_pairs"] += i in selected or j in selected
    return report


def run_fixture():
    cfg = json.loads((HERE / "SOURCE_LOCK_E224.json").read_bytes())
    cfg["calibration_components"] = 4
    cfg["minimum_held_components"] = 3
    raw = {
        "calibration": [
            sample("t0", "Training chart one contains _ and many labels.", "  Ｃａｂ ", "LORRY"),
            sample("t1", "Held duplicate with punctuation beside _ and enough lexical pieces.", "north", "south"),
            sample("t2", "ELLA, after inspecting every calendar number carefully, chose _ today.", "ella", "mentor"),
            sample("t3", "amber zero one two three four _ nine eight seven six five", "celery", "pesto"),
            sample("t4", "red before _ seven old scene", "mango", "pear"),
            sample("t5", "red after _ seven old scene", "fig", "melon"),
            sample("t6", "Private leaf _ with long visible other wording and many registered characters intact now.",
                   "blue", "violet"),
            sample("t7", "During remarkable hours _ moved all of these many blocks carefully.", "brass", "stone"),
            sample("t8", "amber zero one two three four _ nine eight seven six five", "chard", "pesto"),
        ],
        "held": [
            sample("h0", "held   duplicate with punctuation beside _ and enough lexical pieces.", "lorry", "cab"),
            sample("h1", "HUEY, after inspecting every calendar number carefully, chose _ today.", "teacher", "huey"),
            sample("h2", "ochre zero one two three four _ nine eight seven six five", "snow", "rain"),
            sample("h3", "indigo zero one two three four _ nine eight seven six five", "bread", "jam"),
            sample("h4", "amber zero one two XXXX four _ nine eight seven six five", "violet", "orange"),
        ],
    }
    for role in cfg["members"]:
        cfg["members"][role]["rows"] = len(raw[role])
    expected_names = {role["data"] for role in cfg["members"].values()}
    archived = zip_fixture(cfg, raw)
    seen = []
    original_open = ZipFile.open

    def allow_named_open(self, file, *args, **kwargs):
        name = file.filename
        check(name in expected_names, "opened a scorer sidecar or leaderboard member")
        seen.append(name)
        return original_open(self, file, *args, **kwargs)

    with patch.object(ZipFile, "open", allow_named_open):
        inv, read, records = source.inspect_native(archived, cfg)
    check(len(seen) == 2 and set(seen) == expected_names and len(inv) == 6, "narrow archive member scope")
    check(set(read) == set(raw) and all(not v["scorer_member_opened"] for v in read.values()), "sidecar reserve")
    rows = [row for role in source.ROLES for row in records[role]]
    keys = [source.source_keys(row, 6) for row in rows]
    groups, by_row, _ = source.components(rows, keys, cfg)
    idx = {r.qid: i for i, r in enumerate(rows)}
    group = {r.qid: by_row[i] for i, r in enumerate(rows)}
    check(group["t0"] == group["h0"] == group["t1"], "NFKC pair links must transitively connect sentence duplicates")
    check(group["t2"] == group["h1"], "punctuated delexicalized skeleton exact match")
    check(group["t3"] == group["t8"] and group["t3"] != group["h2"] != group["h3"],
          "near-replacement audit must remain separate")
    boundary1 = source.Visible("held", 0, "x1", "Al Fox after the test _ stays near the door.", ("Al Fox", "Al"), None)
    boundary2 = source.Visible("held", 1, "x2", "Cy Doe after the test _ stays near the door.", ("Cy Doe", "Cy"), None)
    lexical_example = source.source_keys(boundary1, 6)
    check(lexical_example.skeleton == source.source_keys(boundary2, 6).skeleton
          and lexical_example.skeleton.count(source.OPTION) == 1, "delex collision or longest boundary handling")
    nonmatching = source.Visible("held", 2, "x3", "Al Foxes after the test _ stays near the door.", ("Al Fox", "Al"), None)
    check(source.source_keys(nonmatching, 6).skeleton != lexical_example.skeleton, "delex replaced a substring")
    short = source.Visible("held", 3, "x4", "Name spoke _ there.", ("Name", "Other"), None)
    check(source.source_keys(short, 6).skeleton is None, "short skeleton merged")
    literal = source.Visible("held", 4, "x5", "Fullwidth ＿ here _ then _ literal.", ("then", "other"), None)
    check(source.source_keys(literal, 6).contrast_window_tokens.count(source.BLANK) == 1,
          "nonblank underscore merged with typed blank")
    explicitly_grouped = deepcopy(cfg)
    explicitly_grouped["official_group_field"] = "official_pair"
    ga = source.Visible("calibration", 0, "g0", "alpha word _ in here.", ("This", "That"), "P")
    gb = source.Visible("held", 0, "g1", "beta source _ in field.", ("Three", "Four"), "P")
    gx = [ga, gb]
    gs, gl, lc = source.components(gx, [source.source_keys(x, 6) for x in gx], explicitly_grouped)
    check(len(gs) == 1 and gl[0] == gl[1] and lc["documented_group"]["cross_split_key_buckets"] == 1,
          "explicit grouping failed when enabled")

    selected, _ = source.select_roles(rows, groups, cfg)
    check(set(selected["calibration"]).isdisjoint({idx[t] for t in ("t0", "t1", "t2")}),
          "calibration retained a held-connected train row")
    check(len(selected["held"]) == 5 and selected["held"] == [idx[f"h{i}"] for i in range(5)], "held is not publisher-complete")
    for selected_set in (set(selected["calibration"]), {idx["t3"], idx["t4"], idx["t6"]}):
        fast = source.one_token_audit(keys, rows, selected_set, by_row, 4)
        brute = brute_audit(keys, rows, selected_set, by_row)
        check(fast == brute and brute["within_held_pairs"] == 1 and brute["cross_pool_pairs"] == 5
              and brute["cross_registered_distinct_components"] == 4,
              "one-token audit differs from exact independent loop")

    carriers, summary = source.qualification(records, cfg)
    check(summary["passed"] and summary["component_counts"]["selected_role_component_overlap"] == 0,
          "generated roster failed")
    check(summary["source_roles"]["held"]["one_pass_order"] == {"forward": 2, "mirror": 3},
          "odd roster not globally balanced")
    for reader, scorer in carriers.values():
        check(all(set(r) == {"id", "sentence", "options", "fixed_one_pass_order"} for r in reader)
              and all(set(r) == {"id", "publisher_ordinal", "publisher_qid", "component", "fixed_one_pass_order"} for r in scorer),
              "reader/scorer outputs share private metadata or carry labels")
        check([r["id"] for r in reader] == [r["id"] for r in scorer]
              and [r["fixed_one_pass_order"] for r in reader] == [r["fixed_one_pass_order"] for r in scorer],
              "reader/scorer private join mismatch")
    changed = {role: [dict(r, answer="2") for r in items] for role, items in raw.items()}
    changed_archive = zip_fixture(cfg, changed)
    with patch.object(ZipFile, "open", allow_named_open):
        _, _, changed_records = source.inspect_native(changed_archive, cfg)
    check(source.qualification(changed_records, cfg) == (carriers, summary),
          "annotation mutation altered group, split, assignment or source receipt counts")

    invalid_cases = [
        ({"qID": "dup", "option1": "a", "option2": "b", "sentence": "one _ two", "answer": 1},
         "invalid-native-choice-label-shape"),
        (dict(raw["held"][0], unseen_field=None), "unexpected-native-schema"),
        (dict(raw["held"][0], sentence="no visible blank"), "native-blank-missing"),
        (dict(raw["held"][0], qID=raw["calibration"][0]["qID"]), "native-qid-maps-to-different-visible-content"),
    ]
    stops = Counter()
    for record, expected_error in invalid_cases:
        malformed = deepcopy(raw)
        malformed["held"][0] = record
        archive = zip_fixture(cfg, malformed)
        try:
            _, _, data = source.inspect_native(archive, cfg)
            source.qualification(data, cfg)
        except source.QualificationError as e:
            check(str(e) == expected_error, "schema stop differs")
            stops[str(e)] += 1
        else:
            raise AssertionError("malformed case did not stop")
    try:
        source.inspect_native(zip_fixture(cfg, raw, {"../outside": ""}), cfg)
    except source.QualificationError as e:
        check(str(e) == "unknown-or-unsafe-member-name", "traversal stop differs")
        stops[str(e)] += 1
    else:
        raise AssertionError("unsafe archive member name admitted")
    too_many = dict(cfg, minimum_held_components=6, calibration_components=100)
    _, denied = source.qualification(records, too_many)
    check(not denied["passed"] and denied["gates"] == {"full_official_development": True,
                                                       "minimum_held_components": False,
                                                       "exact_calibration_components": False},
          "registered insufficient capacity stop failed")
    return {
        "study": cfg["study"], "generated_only": True, "all_checks_pass": True,
        "allowed_member_names_checked": 2, "leaderboard_and_scorer_members_opened": 0,
        "label_mutation_exactly_invariant": True, "one_token_bruteforce_agreement": True,
        "transitive_and_explicit_group_fixture": True, "longest_and_short_skeleton_fixture": True,
        "balanced_and_full_held_fixture": True, "independent_source_role_schemas_exact": True,
        "schema_stop_cases": dict(stops), "capacity_fail_closed": True,
        "qualifier_sha256": source.digest(Path(source.__file__).read_bytes()),
        "fixture_code_sha256": source.digest(Path(__file__).read_bytes()),
        "source_lock_sha256": source.digest((HERE / "SOURCE_LOCK_E224.json").read_bytes()),
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print("E224 generated fixture:", source.store(p.parse_args().output, run_fixture()))
