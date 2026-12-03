"""Generated-only geometry, sham, scorer and score-before-key fixture for E665."""

import argparse
from collections import Counter
from copy import deepcopy
from itertools import permutations
import hashlib
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import grade_e665 as grade
import rank_e665 as rank
import source_e665 as s


class ToyEncoder:
    """Reproducible token-vector shape exercise, independent of publisher assets."""

    def tokens(self, texts):
        return {text: tuple(text.encode("utf-8")) for text in set(texts)}

    def encode(self, tokens):
        rows = {}
        for row in set(tokens):
            digest = hashlib.sha256(bytes(row)).digest()[:8]
            raw = tuple((i - 128) / 128 for i in digest)
            norm = math.sqrt(sum(i * i for i in raw))
            rows[row] = tuple(i / norm for i in raw)
        return rows, {"512": len(rows)}

    def canary(self):
        return {"fixed_shape_repeat_exact": True, "duplicate_token_row_exact": True,
                "distinct_generated_row_differs": True}

    versions = {}
    assets = {}


def parts(n, cap=None):
    if n == 0:
        yield ()
        return
    for first in range(min(n, cap or n), 0, -1):
        for rest in parts(n - first, first):
            yield (first, *rest)


def test_maximal_sham():
    cases = 0
    for n in range(1, 9):
        for counts in parts(n):
            values = [str(i) for i, count in enumerate(counts) for _ in range(count)]
            placement = s.replacement(values)
            assert Counter(placement) == Counter(values)
            assert sum(a != b for a, b in zip(values, placement, strict=True)) == max(
                sum(a != b for a, b in zip(values, plan, strict=True))
                for plan in permutations(values)
            )
            cases += 1
    return cases


def table(identity, label, *, value="生成值"):
    return {
        "table_id": identity, "table_type": "hierarchical", "file_name": "invented-" + identity,
        "cell_ID_matrix": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "chinese_cell_value_list": ["空", "甲时", "乙时", label, value, "壹", "乙地", "贰", "叁"],
        "english_cell_value_list": ["unused"] * 9,
        "row_attribute": [3, 6], "row_index": [],
        "column_attribute": [1, 2], "column_index": [],
    }


def setup():
    first = table("invented-one", "甲地")
    second = table("invented-two", "另地")
    source_tables = [first, second]
    questions = []
    for i, item in enumerate(source_tables):
        for ordinal, target in enumerate((4, 5, 7)):
            questions.append({"question_id": "invented-question-" + str(i * 3 + ordinal),
                              "table_id": item["table_id"], "file_name": item["file_name"],
                              "question_type": "single_cell", "answer_cell_list": [target],
                              "chinese_question": "甲地甲时生成问题" + str(ordinal),
                              "english_question": "unused"})
    bodies = {s.e658.QUESTIONS: s.wire(questions), s.e658.TABLES: s.wire(source_tables)}
    parent = {"denominators": {"questions": 6, "tables": 2, "table_types": {"hierarchical": 2}}}
    lock = {"study": s.STUDY, "scope": "generated-owner-test", "e658_census_sha256": "f" * 64,
            "e660_stop_sha256": "a" * 64, "endpoints": 6, "tables": 2,
            "candidate_occurrences_per_arm": 54, "minimum_engaged_endpoints": 3,
            "minimum_engaged_tables": 2, "bootstrap": {"draws": 128, "table_seed": 665017,
                                                      "component_seed": 665019},
            "encoder": {"revision": "generated", "cpu_threads": 4, "packages": {}, "assets": {}}}
    return first, bodies, parent, lock


def stop(reason, fn, *args):
    try:
        fn(*args)
    except s.Stop as err:
        assert str(err) == reason, (str(err), reason)
    else:
        raise AssertionError("expected refusal " + reason)


def test_projection_and_score():
    first, bodies, parent, lock = setup()
    blind, keys, motion = s.project_payload(bodies, parent, lock)
    assert motion["row_attribute"] == {"attached_slots": 8, "moved_slots": 8}
    assert motion["column_attribute"] == {"attached_slots": 8, "moved_slots": 8}
    assert keys[0]["target"] == 4 and keys[0]["row_rivals"] == [5] and keys[0]["column_rivals"] == [7]
    assert len(blind["tables"]) == 2 and all(len(v) == 6 for v in (keys, blind["requests"]))
    assert all(set(item) == {"table", "question"} for item in blind["requests"])
    assert blind["tables"][0][0] == [[cell, None, None] for cell in first["chinese_cell_value_list"]]
    assert blind["tables"][0][1][4] == ["生成值", "甲地", "甲时"]
    assert blind["tables"][0][2][4] == ["生成值", "乙地", "乙时"]
    assert keys[0]["cluster"] == keys[3]["cluster"]
    assert list(rank.lexical_terms("Ａ１ 地-区")) == [
        ("a",), ("1",), ("a", "1"), ("地",), ("区",),
    ]

    scored, geometry = rank.score_payload(blind, ToyEncoder())
    widths = s.blind_shapes(blind, lock)
    grade.validate_scores(scored, blind, widths)
    components = grade.check_key(keys, blind, widths)
    summary = grade.analyze(blind, scored, keys, components, lock)
    assert summary["decision"]["movement_gate_passed"] and summary["movement"]["e5_engaged_endpoints"] == 6
    assert summary["project_dependence_components_represented"] == 1
    assert geometry["unique_token_rows"] == geometry["unique_text_inputs"]
    broken = deepcopy(scored)
    broken["scores"][0][0][0][0] += 1
    # Slot 0 is a header and the exact document is reused across all arms.
    stop("identical-input-scores-not-exact", grade.validate_scores, broken, blind, widths)

    no_move = deepcopy(scored)
    for methods in no_move["atom_ids_by_table"]:
        for row in methods:
            row[2] = row[1]
    for methods in no_move["scores"]:
        for row in methods:
            row[2] = row[1]
    no_move_summary = grade.analyze(blind, no_move, keys, components, lock)
    assert not no_move_summary["decision"]["movement_gate_passed"]
    assert not no_move_summary["decision"]["exploratory_positive_signal"]

    collision = grade.endpoints([1.0, 1.0, 0.0], [0, 0, 1],
                                {"target": 1, "row_rivals": [0], "column_rivals": [2]})
    assert collision["strict_collision_impossible"] and collision["stable_top1_collision_impossible"]
    assert not collision["strict_both_lanes"] and not collision["stable_top1"]
    assert collision["complete_at5"]
    return blind, keys, motion, lock, summary


def test_custody(blind, keys, motion, lock):
    stage_pin = "c" * 64
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        worker, owner, scores, result = [root / k for k in ("worker", "owner", "scores", "result")]
        s.private_dir(worker)
        s.private_dir(owner)
        common = {"study": s.STUDY, "scope": lock["scope"], "stage_sha256": stage_pin,
                  "e658_census_sha256": lock["e658_census_sha256"], "arms": list(s.ARMS),
                  "e660_stop_sha256": lock["e660_stop_sha256"], "endpoints": lock["endpoints"],
                  "tables": lock["tables"],
                  "candidate_occurrences_per_arm": lock["candidate_occurrences_per_arm"]}
        blind_seal = {**common, "status": "sealed-blind-owner-local-carrier", "contains_truth": False,
                      "all_test_or_train_sources_unopened": True, "motion_by_role_on_unique_tables": motion,
                      "private": s.write_private(worker / s.BLIND, s.wire(blind))}
        blind_pin = s.write_private(worker / s.BLIND_SAFE, s.wire(blind_seal))["sha256"]
        key_seal = {**common, "status": "sealed-owner-key", "blind_receipt_sha256": blind_pin,
                    "private": s.write_private(owner / s.KEY, s.wire(keys))}
        key_pin = s.write_private(owner / s.KEY_SAFE, s.wire(key_seal))["sha256"]
        with patch.object(rank, "FrozenE5", lambda *_: ToyEncoder()):
            receipt = rank.rank(worker, blind_pin, stage_pin, lock, root / "no-assets", scores)
        chosen = receipt["score_receipt_sha256"]
        visited = []
        original_reader = s.read_safe

        def audited_reader(path, name, pin):
            visited.append(name)
            return original_reader(path, name, pin)

        with patch.object(s, "read_safe", audited_reader):
            stop("owner-phase-receipt-pin", grade.grade, worker, blind_pin, scores,
                 "0" * 64, owner, key_pin, stage_pin, lock, result)
        assert visited == [s.BLIND_SAFE, s.SCORE_SAFE]
        visited.clear()
        with patch.object(s, "read_safe", audited_reader):
            safe = grade.grade(worker, blind_pin, scores, chosen, owner, key_pin, stage_pin, lock, result)
        assert visited == [s.BLIND_SAFE, s.SCORE_SAFE, s.KEY_SAFE]
        raw = (result / "grade.safe.json").read_bytes()
        assert safe["grade_receipt_sha256"] == s.sha(raw)
        assert s.decode(raw)["all_scores_authenticated_before_key"] is True
        assert "生成".encode("utf-8") not in raw and b"invented" not in raw
        stop("fresh-output-required", grade.grade, worker, blind_pin, scores, chosen,
             owner, key_pin, stage_pin, lock, result)


def test_parent_replay():
    _, bodies, parent, lock = setup()
    parent["publisher_commit"] = "invented-publisher"
    parent["denominators"]["structural_groups"] = 1
    parent["required_floors"] = {"eligible_questions": 8, "represented_tables": 4,
                                 "represented_structural_groups": 2}
    parent["objects"] = {name: {"url": "generated/" + name, "bytes": len(raw),
                                 "git_blob_sha1": s.e658.git_blob_sha1(raw)}
                         for name, raw in bodies.items()}
    objects = {name: {**parent["objects"][name], "sha256": s.sha(raw)}
               for name, raw in bodies.items()}
    manifest = {"study": s.e658.STUDY, "scope": s.e658.ROLE, "publisher_commit": "invented-publisher",
                "c_uda_computational_use_confirmed": True, "objects": objects}
    manifest_raw = s.wire(manifest)
    lock["e658_capture_sha256"] = s.sha(manifest_raw)
    lock["e658_stage_sha256"] = "a" * 64
    generated_census = s.e658.census(bodies, parent)
    prior = {**generated_census, "stage_sha256": lock["e658_stage_sha256"],
             "source_manifest_sha256": lock["e658_capture_sha256"],
             "source_object_sha256": {name: x["sha256"] for name, x in objects.items()}}
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        e658_output = root / "dev-census-v2"
        e658_output.mkdir(mode=0o700)
        s.write_private(root / s.e658.MANIFEST, manifest_raw)
        for name, raw in bodies.items():
            s.write_private(root / name, raw)
        claim = s.write_private(e658_output / "census.safe.json", s.wire(prior))
        lock["e658_census_sha256"] = claim["sha256"]
        assert s.pinned_census(root, parent, lock) == bodies
        result = root / "projection"
        with patch.object(s.e658, "verify_stage", lambda *_: parent):
            sealed = s.project(root, "b" * 64, lock, result)
        assert sealed["status"] == "sealed-blind-owner-local-carrier"
        blind_file = result / s.WORKER / s.BLIND
        assert b'"target"' not in blind_file.read_bytes()
        assert (result / s.OWNER / s.KEY).exists()
        stop("e658-exact-census-pin", s.pinned_census, root, parent,
             {**lock, "e658_census_sha256": "b" * 64})


def test_tensor_pooling():
    import torch
    from types import SimpleNamespace

    class GeneratedTorchModel:
        def __call__(self, *, input_ids, attention_mask):
            assert input_ids.shape == attention_mask.shape == (16, 32)
            base = input_ids.to(dtype=torch.float32)
            hidden = torch.stack((base, 3 * base + 1), dim=-1)
            return SimpleNamespace(last_hidden_state=hidden)

    reader = rank.FrozenE5.__new__(rank.FrozenE5)
    reader.torch, reader.model = torch, GeneratedTorchModel()
    reader.pad, reader.widths, reader.batch, reader.dim = 999, (32,), 16, 2
    observed = reader.batch_fn([(1, 3), (1, 3), (4,)], 32)
    expected = [(2.0, 7.0), (2.0, 7.0), (4.0, 13.0)]
    for actual, values in zip(observed, expected, strict=True):
        normalizer = math.hypot(*values)
        assert math.dist(actual, [v / normalizer for v in values]) < 1e-7
    assert observed[0] == observed[1] and observed[0] != observed[2]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", type=Path, required=True)
    args = cli.parse_args()
    blind, keys, moves, lock, summary = test_projection_and_score()
    test_custody(blind, keys, moves, lock)
    test_parent_replay()
    test_tensor_pooling()
    safe = {"status": "generated-fixture-pass", "exact_multiset_permutation_exhaustive_cases": test_maximal_sham(),
            "generated_endpoints": 6, "generated_banks": 2, "candidate_occurrences_per_arm": 54,
            "generated_motion_gate_passed": summary["decision"]["movement_gate_passed"],
            "exact_scores_before_owner_key_pass": True, "exact_generated_parent_replay_pass": True,
            "generated_cpu_masked_pooling_pass": True, "model_or_native_data_opened": False}
    with args.emit.open("xb") as stream:
        stream.write(s.wire(safe))


if __name__ == "__main__":
    main()
