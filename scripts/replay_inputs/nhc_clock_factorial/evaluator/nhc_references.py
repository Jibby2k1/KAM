"""Grade five deterministic NHC reference choices under the frozen reader metrics."""
from argparse import ArgumentParser
from collections import Counter
from datetime import timedelta
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import nhc_grade as grade
import nhc_reader as reader


ADMISSION_SHA = "d720686e57784fde711a107b11caffc8c116c0a53eec0ba31d9d275efe91976f"
ORACLE_SHA = "dd3bbb4d0ae86c4e6761526e431fd1966c06e7560669f5ca61c7f22d98ae3dc8"
REFERENCES = ("typed_oracle", "earliest", "latest", "first_visible", "last_visible")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_json(path, expected):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == expected, "Pin mismatch for " + path.name)
    return json.loads(payload)


def load_oracle(path):
    require(reader.digest(path) == ORACLE_SHA, "Exact independent visible-parser pin mismatch")
    spec = importlib.util.spec_from_file_location("frozen_nhc_visible_oracle", path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    return oracle


def validate_seal(seal, trial_hash):
    require(set(seal) == {"backend", "trial_lock_sha256", "generated_sha256", "raw_score_sha256",
                          "opened_truth"}, "Unexpected pre-label score seal schema")
    require(seal["backend"] in ("cuda", "metal") and seal["opened_truth"] is False and
            seal["trial_lock_sha256"] == trial_hash and DIGEST.fullmatch(seal["generated_sha256"]),
            "Score seal does not prove the frozen trial preceded label access")
    assignments = {"untouched"}
    if seal["backend"] == "cuda":
        assignments.update(f"{arm}-{seed}" for arm in reader.ARMS for seed in reader.SEEDS)
    hashes = seal["raw_score_sha256"]
    require(set(hashes) == assignments and all(DIGEST.fullmatch(v) for v in hashes.values()),
            "Incomplete or malformed raw-score commitment set")


def reference_choices(row, oracle):
    prompt = row["prompt"]
    records, storm, valid, cutoff, kind, choices = oracle.parsed(prompt)
    shown = [row for row in records if (row["atcf"], row["valid"]) == (storm, valid)]
    require(len(shown) == 2, "Expected exactly two displayed versions for the requested key")
    oldest, newest = sorted(shown, key=lambda row: row["issue"])
    require(newest["issue"] - oldest["issue"] == timedelta(hours=12), "Invalid version clocks")
    require(cutoff in (newest["issue"] - timedelta(minutes=1), newest["issue"]),
            "Cutoff is outside the exact two-authorized-clock comparison")
    typed = newest if newest["issue"] <= cutoff else oldest
    require(typed["issue"] <= cutoff, "No support available at the printed cutoff")
    candidates = (typed, oldest, newest, shown[0], shown[-1])

    def as_choice(row):
        if kind == "support":
            return "Bulletin " + row["document"]
        return str(row["wind"]) + " knots"

    symbols = {}
    for key, candidate in zip(REFERENCES, candidates, strict=True):
        offer = as_choice(candidate)
        require(offer in choices, "Reference answer is missing from the two offered choices")
        symbols[key] = "AB"[choices.index(offer)]

    established = oracle.oracle(prompt)
    require(kind == row["question"] and established["eligible_target_versions"] ==
            (1 if row["cutoff"] == "before" else 2), "Visible stem disagrees with scoring geometry")
    require(tuple(symbols[name] for name in ("typed_oracle", "latest", "first_visible", "last_visible")) ==
            tuple(established[key] for key in ("expected", "latest_only", "first_visible_matching",
                                               "last_visible_matching")),
            "Reference parser diverges from the originally frozen visible oracle")
    return symbols, established


def strict_summaries(records):
    # The grader only uses signs for these deterministic metrics. Do not expose
    # NLL from the synthetic +/-1 sign encoding, which is not a probability.
    return {tag: {name: value for name, value in row.items() if not name.endswith("_nll")}
            for tag, row in grade.summaries(records).items()}


def evaluate_panel(blind, truth, oracle):
    true_pairs = grade.indexed(truth, "pair_id")
    require(set(true_pairs) == {o["pair_id"] for o in blind}, "Blind/truth pair mismatch")
    data = {r: {} for r in REFERENCES}
    block_rows = {}
    checks = 0
    for pair in blind:
        pair_id = pair["pair_id"]
        expected = true_pairs[pair_id]
        expected_rows = grade.indexed(expected["views"], "id")
        require(set(expected_rows) == {v["id"] for v in pair["views"]}, "Blind/truth view mismatch")
        scored = {name: [] for name in REFERENCES}
        for row in pair["views"]:
            options, established = reference_choices(row, oracle)
            source = expected_rows[row["id"]]
            require(all(source[field] == value for field, value in established.items()),
                    "Displayed exact reference disagrees with sealed source truth")
            for name, label in options.items():
                # Fixed signed margin solely for populating the same grading
                # function as model scores. Dummy token count is never reported.
                scored[name].append({"id": row["id"], "tokens": 1,
                                     "raw_ab": [1, 0] if label == "A" else [0, 1]})
            checks += 1
        for name, rows in scored.items():
            scores = {"pair_id": pair_id, "block": pair["block"], "views": rows}
            data[name][pair_id] = grade.points(expected, pair, scores)
        block_rows.setdefault(pair["block"], []).append(pair_id)
    tables = {}
    for name, rows in data.items():
        tables[name] = {"overall": strict_summaries(rows),
                        "by_block": {b: strict_summaries({i: rows[i] for i in units})
                                     for b, units in sorted(block_rows.items())}}
    return tables, checks, {key: len(rows) for key, rows in sorted(block_rows.items())}


def references(work, oracle_path, expected_score_seal, out):
    require(__debug__, "The frozen grader uses assertion-based schema checks")
    require(bool(DIGEST.fullmatch(expected_score_seal)), "Expected exact external score seal SHA-256")
    seal = checked_json(work / "score-seal.json", expected_score_seal)
    trial_hash = reader.digest(work / "trial-lock.json")
    validate_seal(seal, trial_hash)
    trial = reader.lock(work)
    require(reader.digest(work / "trial-lock.json") == trial_hash, "Frozen trial changed during lock check")
    require(trial["admission_sha256"] == ADMISSION_SHA and
            trial["grade_sha256"] == reader.digest(Path(grade.__file__)), "Wrong source or grading lock")
    admission = checked_json(work / "source-admission.json", ADMISSION_SHA)
    oracle = load_oracle(oracle_path)
    tables, counts = {}, {}
    for phase, n in reader.PANELS.items():
        rows = {}
        for kind in ("blind", "truth"):
            path = work / kind / f"{phase}.json"
            recorded = admission["private_commitments"][f"{kind}/{phase}.json"]
            require(recorded["sha256"] == trial[kind][phase] and recorded["bytes"] == path.stat().st_size,
                    "Source and trial commitment mismatch")
            rows[kind] = checked_json(path, recorded["sha256"])
        require(reader.geometry(rows["blind"], n) == trial["counts"][phase], "Wrong reader geometry")
        table, checks, blocks = evaluate_panel(rows["blind"], rows["truth"], oracle)
        require(checks == n * 32 and blocks == admission["counts"][phase]["blocks"],
                "Wrong fixed split or block counts")
        tables[phase] = table
        counts[phase] = {"matched_pairs": n, "visible_oracle_source_agreements": checks, "blocks": blocks}
    report = {"counts": counts, "tables": tables, "source_admission_sha256": ADMISSION_SHA,
              "trial_lock_sha256": trial_hash, "score_seal_sha256": expected_score_seal,
              "independent_visible_parser_sha256": ORACLE_SHA,
              "grading_sha256": trial["grade_sha256"],
              "deterministic_reference_nll": None,
              "score_commitments_checked_without_opening_model_files": True}
    reader.write(out, report)
    print("Verified typed and four deterministic reference choices across both sealed panels.")


def fixture(oracle_path):
    oracle = load_oracle(oracle_path)
    blind = {"pair_id": "generated", "block": "fixture", "views": []}
    truth = {"pair_id": "generated", "block": "fixture", "views": []}
    storms = ("AL912022", "EP912022")
    snippets = []
    for slot, storm in enumerate(storms):
        for version, issue, valid_day, wind in ((0, "2100 UTC MON JAN 31 2022", "01", 35 + slot),
                                                 (1, "0900 UTC TUE FEB 1 2022", "01", 45 if slot == 0 else 36)):
            label = "D" + str(1 + slot * 2 + version) * 8
            snippets.append(
                f"Bulletin {label}\nTEST FORECAST/ADVISORY NUMBER {1 + version}\n"
                f"NWS NATIONAL HURRICANE CENTER MIAMI FL  {storm}\n{issue}\nForecast excerpt\n"
                f"FORECAST VALID {valid_day}/1800Z  1.0N 2.0W\nMAX WIND {wind} KT...GUSTS 65 KT.")
    rosters = ((0, 2, 1, 3), (3, 1, 2, 0))
    clock = ("2022-02-01T08:59Z", "2022-02-01T09:00Z")
    for slot, (c, cutoff), kind, order, layout in product(
            (0, 1), enumerate(reader.CUTOFFS), reader.ROLES, (0, 1), (0, 1)):
        first = "D" + str(1 + slot * 2) * 8
        second = "D" + str(2 + slot * 2) * 8
        opts = ((f"Bulletin {first}", f"Bulletin {second}") if kind == "support"
                else (("35 knots", "45 knots") if slot == 0 else ("36 knots", "45 knots")))
        a, b = opts[::-1] if layout else opts
        context = "\n\n".join(snippets[i] for i in rosters[order])
        prompt = (f"Use only the shown archival synthetic fixtures.\n\n{oracle.BANK_HEADER}{context}"
                  f"{oracle.QUERY_HEADER}Storm ATCF identifier: {storms[slot]}\n"
                  f"Forecast valid UTC: 2022-02-01T18:00Z\nRecorded issue cutoff UTC (inclusive): {clock[c]}\n"
                  f"{oracle.QTEXT[kind]}\nA. {a}\nB. {b}\nAnswer exactly A or B.")
        identifier = str(len(blind["views"]))
        target_canonical = c if kind == "support" or slot == 0 else 0
        expected_ab = "AB"[target_canonical ^ layout]
        other_known = oracle.oracle(prompt)
        assert other_known["expected"] == expected_ab
        assert other_known["correct_document"] == (first, second)[c]
        assert other_known["correct_wind_kt"] == ((35, 45)[c] if slot == 0 else 36)
        assert other_known["eligible_target_versions"] == c + 1
        blind["views"].append({"id": identifier, "prompt": prompt, "storm_slot": slot,
                               "question": kind, "cutoff": cutoff, "record_order": order,
                               "option_order": layout, "alignment": 1 - 2 * layout})
        truth["views"].append({"id": identifier, "source_class": grade.CLASSES[slot],
                               "correct_sign": 1 - 2 * target_canonical, **other_known})
    assert reader.geometry([blind], 1) == 32
    table, checks, blocks = evaluate_panel([blind], [truth], oracle)
    assert checks == 32 and blocks == {"fixture": 1}
    for name, report in table.items():
        for tag, data in report["overall"].items():
            exact = name == "typed_oracle"
            assert data["strict_support_both_cutoffs"]["correct"] == int(exact)
            assert data["strict_joint_both_cutoffs"]["correct"] == int(exact)
            assert data["strict_value_both_cutoffs"]["correct"] == int(exact or tag == "stable")
            assert data["pooled_support_point_accuracy"] == (1.0 if exact else 0.5)
            assert data["pooled_value_point_accuracy"] == (1.0 if exact or tag == "stable" else 0.5)
            assert data["pooled_ties"] == data["raw_ties"] == 0
            assert all(not k.endswith("_nll") for k in data)
        assert report["by_block"]["fixture"] == report["overall"]
    assert table["earliest"]["overall"]["changed"]["support_before_order_accuracy"] == 1
    assert table["latest"]["overall"]["changed"]["support_before_order_accuracy"] == 0
    assert table["first_visible"]["overall"]["changed"]["support_before_order_accuracy"] == 0.5
    assert table["last_visible"]["overall"]["changed"]["support_before_order_accuracy"] == 0.5
    hash_0, hash_1 = "0" * 64, "1" * 64
    generated_seal = {"backend": "metal", "trial_lock_sha256": hash_0, "generated_sha256": hash_1,
                      "opened_truth": False, "raw_score_sha256": {"untouched": hash_1}}
    validate_seal(generated_seal, hash_0)
    for altered, expected in ((dict(generated_seal, opened_truth=True), hash_0),
                              (dict(generated_seal, backend="cuda"), hash_0), (generated_seal, hash_1)):
        try:
            validate_seal(altered, expected)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid synthetic score seal was accepted")
    with TemporaryDirectory() as work:
        try:
            references(Path(work), oracle_path, "not-a-hash", Path(work) / "unused.json")
        except ValueError:
            pass
        else:
            raise AssertionError("Missing external seal was not rejected before panel access")
    print("Generated 32-view reference, cutoff, mirror, changed/stable and seal fixtures passed.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--expected-score-seal")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fixture:
        if args.work or args.expected_score_seal or args.out:
            parser.error("--fixture accepts only --oracle")
        fixture(args.oracle)
    else:
        if not (args.work and args.expected_score_seal and args.out):
            parser.error("--work, --expected-score-seal and --out are required")
        references(args.work, args.oracle, args.expected_score_seal, args.out)
