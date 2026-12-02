"""Generated scoreboard math and complete reader-to-scorer custody replay."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from common import digest, read, require, write
import grade_e224 as scorer
import materialize_e224 as material
from release_e224 import calibration_offsets, design, gate, pins
from serve_e224 import raw_columns_equal, shape_batches


def base_shape():
    lock = {"bootstrap": {"draws": 7, "seed": 51}}
    groups = ["A", "B", "B", "C", "C", "C"]
    v = np.array([[0, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 1]], dtype=float)
    rng = np.random.default_rng(51)
    draw = rng.integers(0, 3, size=(7, 3))
    output = []
    for sample in draw:
        sel = [i for j in sample for i, g in enumerate(groups) if g == "ABC"[j]]
        output.append(v[:, sel].mean())
    boot = scorer.interval(v, groups, lock)
    require(boot["point"] == v.mean() and np.allclose(boot["conditional_95"], np.quantile(output, [.025, .975])),
            "unequal-cluster bootstrap does not preserve micro denominator")
    return True


def score_math(lock, models):
    truth = np.asarray([1., -1., 1., -1.])
    order = np.asarray([True, True, False, False])
    raw = np.asarray([[3., -1.], [-2., 2.], [1., 3.], [1., 1.]])
    result = scorer.measures(raw, truth, order, wino=1., gap=2.)
    require(result["correct"]["raw_strict_both"].tolist() == [True, True, False, False], "raw strict math")
    require(result["correct"]["raw_pooled"].tolist() == [True, True, False, False], "pool math")
    require(result["correct"]["wino_assigned_one_pass"].tolist() == [True, True, False, False], "Wino offset math")
    require(result["correct"]["gap_assigned_one_pass"].tolist() == [True, True, False, False], "GAP offset math")
    require(result["ties"]["raw_pooled"].tolist() == [False, False, False, True]
            and result["ties"]["wino_assigned_one_pass"].tolist() == [False, False, False, True],
            "strict ties not separately accounted")
    require(np.isclose(result["nll"]["wino_assigned_one_pass"][-1], np.log(2.)), "binary NLL at zero")
    require(scorer.invariant_pick("Zinc", "Aloe") == -scorer.invariant_pick("Aloe", "Zinc"), "canonical swap invariance")
    require(raw_columns_equal([[2., -0.]], [[2., -0.]]) and not raw_columns_equal([[2., 0.]], [[2., -0.]]),
            "raw repeat fails signed-zero bitwise witness")
    metrics = scorer.held_decisions({tag: result for tag in models}, ["a", "a", "b", "c"], lock)
    require(not metrics["matched"]["raw_strict_replication_passed"] and metrics["matched"]["raw_pooled_equivalence_passed"]
            and all(metrics["prospective_offsets"][arm][shift]["equivalence_passed"]
                    for arm in ("untouched", "kam", "dot") for shift in ("wino", "gap")),
            "conditional arithmetic empty contrast or equivalence gates differ")


def generated_run(tmp, cfg, lock, models, qualification):
    n = lock["source_role_rows"]["calibration"]
    a = SimpleNamespace(role="calibration", offset_file=None, offset_pin=None, dev_decision=None, dev_pin=None,
                        source=tmp / "receipt.json", source_root=tmp / "native", archive=tmp / "fixture.zip",
                        run=tmp / "raw", output=tmp / "offsets.json")
    a.run.mkdir()
    d = a.source_root / "calibration"
    (d / "reader-private").mkdir(parents=True)
    (d / "scorer-private").mkdir()
    native_rows, rows, joins = [], [], []
    for i in range(n):
        sentence = "The actor playing a baker greeted _ beside the long corridor."
        candidate = ["Luca", "René"]
        y = "1" if i % 2 else "2"
        order = "forward" if i < n // 2 else "mirror"
        native_rows.append({"qID": f"test-{i}", "sentence": sentence, "option1": candidate[0],
                            "option2": candidate[1], "answer": y})
        rows.append({"id": i, "sentence": sentence, "options": candidate, "fixed_one_pass_order": order})
        joins.append({"id": i, "publisher_ordinal": i, "publisher_qid": f"test-{i}",
                      "component": f"g-{i}", "fixed_one_pass_order": order})
    a_doc = dict(study=lock["source_study"], role=a.role, rows=n)
    b = write(d / "reader-private/source.json", dict(a_doc, records=rows))
    s = write(d / "scorer-private/join.json", dict(a_doc, records=joins))
    statements = ("\n".join(json.dumps(x) for x in native_rows) + "\n").encode()
    labels = ("\n".join(r["answer"] for r in native_rows) + "\n").encode()
    data_member, score_member = "demo/cal.jsonl", "demo/cal-labels.lst"
    with ZipFile(a.archive, "w") as z:
        z.writestr(data_member, statements)
        z.writestr(score_member, labels)
        z.writestr("demo/held.jsonl", b"do not open")
        z.writestr("demo/test.jsonl", b"do not open")
        side = z.getinfo(score_member)
    lock = dict(lock, archive_sha256=digest(a.archive), archive_bytes=a.archive.stat().st_size)
    q = deepcopy(qualification)
    q["private_commitments"]["calibration"] = {"blind_source_sha256": b, "scorer_join_sha256": s}
    q["member_reads"]["calibration"] = {"member": data_member, "scorer_reserved_member": score_member, "rows": n,
                                        "scorer_reserved_bytes": side.file_size, "scorer_reserved_crc32": f"{side.CRC:08x}",
                                        "inflated_sha256": sha256(statements).hexdigest()}
    envelope = {"study": lock["study"], "role": a.role}
    receipt = {**envelope, "rows": n, "presentations": 2 * n, "frozen_protocol_pins": pins(),
               "source_qualification_sha256": lock["source_qualification_sha256"],
               "source_readback_sha256": lock["source_readback_sha256"], "label_ids": [362, 426],
               "qualified_blind_source_sha256": b, "qualified_scorer_join_sha256": s,
               "reader_wire_sha256": "1" * 64, "width_buckets": {"64": 2 * n},
               "scorer_role_opened": False, "held_source_opened": False,
               "native_sentence_candidate_and_blank_offsets_exact": 2 * n, "offsets_sha256": None,
               "calibration_decision_sha256": None}
    a.source_pin = write(a.source, receipt)
    score_pins = {}
    expected_offsets = {}
    batch_shapes = shape_batches(receipt, cfg)
    fixtures = {}
    for j, (tag, model) in enumerate(models.items()):
        expected_offsets[tag] = float(j)
        cols = []
        for i, r in enumerate(native_rows):
            truth = 1 if r["answer"] == "1" else -1
            cols.extend([{"id": i, "view": view, "label_logits": [j + sign * truth * 3., 0.]}
                         for view, sign in enumerate([1, -1])])
        score_pins[tag] = write(a.run / f"private-{tag}.json",
                                {**envelope, "tag": tag, "score_source_pin": a.source_pin,
                                 "reader_wire_sha256": receipt["reader_wire_sha256"],
                                 "adapter_sha256": model["adapter_sha256"], "by_view": cols,
                                 "peak": {"allocated": 20, "reserved": 23},
                                 "timing": {"64": {"batches": batch_shapes[64], "repeat_bitwise_equal": True,
                                                   "repeat_batch_times_s": [.01]}}})
        fixtures[tag] = {"generated_e191_canary": dict.fromkeys(scorer.CANARY, True)}
    admitted = write(a.run / "generated-admission.json",
                     {**envelope, "source_pin": a.source_pin, "go": True, "wire_opened": False,
                      "shape_body_batches_before_fixed_width_repeats": {"64": batch_shapes[64]},
                      "all_in_projected_seconds": 123., "peak_bytes": 39, "checkpoints": fixtures})
    a.seal = write(a.run / "score-seal.json",
                    {**envelope, "frozen_protocol_pins": pins(), "source_receipt_sha256": a.source_pin,
                     "reader_wire_sha256": receipt["reader_wire_sha256"], "runtime": cfg["runtime"],
                     "offsets_sha256": None, "calibration_decision_sha256": None, "complete": True,
                     "all_native_access_after_generated_admission": True, "scorer_labels_available": False,
                     "admission_sha256": admitted, "scores": score_pins})
    a.terminal_pin = write(a.run / "terminal.json",
                           {**envelope, "status": "sealed-complete", "score_seal_sha256": a.seal, "elapsed_seconds": 3.})
    with patch.object(scorer, "open_gold", side_effect=AssertionError("offset fit touched labels")):
        with redirect_stdout(StringIO()):
            scorer.fit(a, cfg, lock, models, q)
    a.fitted, a.fitted_pin = a.output, digest(a.output)
    require(calibration_offsets(a.fitted, a.fitted_pin, lock, models)["offsets"] == expected_offsets,
            "positive generated unlabeled mean fit")
    visited = []
    orig = ZipFile.open
    def role_open(self, name, *args, **kwargs):
        require(name.filename in (data_member, score_member), "unrelated archive member accessed by scorer")
        visited.append(name.filename)
        return orig(self, name, *args, **kwargs)
    a.output = tmp / "decision.json"
    with patch.object(ZipFile, "open", role_open), redirect_stdout(StringIO()):
        scorer.grade(a, cfg, lock, models, q)
    decision = read(a.output)
    require(visited == [data_member, score_member] and decision["competence"]["passed"]
            and decision["competence"]["untouched_pooled_correct"] == n
            and decision["competence"]["invariant_choice_correct"] == n // 2
            and decision["publisher_sidecar_labels_equal"], "generated post-seal source grade")
    release = SimpleNamespace(role="held", offset_file=a.fitted, offset_pin=a.fitted_pin, dev_decision=a.output,
                              dev_pin=digest(a.output), source_root=tmp / "unreachable-held")
    require(gate(release, lock, models)[1]["competence"]["passed"], "positive generated calibrated release")
    stop = deepcopy(decision)
    stop["competence"] = dict(stop["competence"], passed=False)
    release.dev_decision = tmp / "failed-decision.json"
    release.dev_pin = write(release.dev_decision, stop)
    for path, pin in ((None, None), (release.dev_decision, release.dev_pin)):
        release.dev_decision, release.dev_pin = path, pin
        with patch.object(material, "design", return_value=(cfg, lock, models, q)), \
                patch.object(material, "open_tokenizer", side_effect=AssertionError("held tokenizer admitted before gate")):
            try:
                material.prepare(release)
            except ValueError:
                pass
            else:
                raise AssertionError("missing or failed release opened held")
    a.output = tmp / "tampered-output.json"
    with (a.run / f"private-{next(iter(models))}.json").open("ab") as f:
        f.write(b" ")
    with patch.object(scorer, "open_gold", side_effect=AssertionError("changed score opened labels")):
        try:
            scorer.grade(a, cfg, lock, models, q)
        except ValueError:
            pass
        else:
            raise AssertionError("modified score passed exact seal")
    require(not a.output.exists(), "tampered score emitted a decision")


def main(output):
    cfg, lock, models, qualification = design()
    score_math(lock, models)
    with TemporaryDirectory(prefix="kam-e224-cpu-fixture-") as scratch:
        generated_run(Path(scratch), cfg, lock, models, qualification)
    print("E224 generated score and custody fixture", write(output, {
        "generated_only": True, "component_weighting_exact": base_shape(),
        "native_scores_and_calibration_choices_generated": True, "raw_mirror_pool_offset_tie_nll_exact": True,
        "full_seven_checkpoint_headers_and_repeat_checks": True, "offset_fit_has_no_label_access": True,
        "calibration_competence_dual_seal_success": True, "held_missing_or_negative_gate_denied": True,
        "tampered_score_denied_before_label_access": True, "real_role_files_opened": 0,
        "frozen_protocol_pins": pins()}, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
