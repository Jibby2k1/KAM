"""Generated CPU score maps and sealed official-role custody fixtures."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from math import ceil, fsum, log
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from common import checked, digest, read, require, write
from geometry import Decoder, build, structural_fixture
import grade_e233 as grade
import materialize_e233 as material
from prepare_source import open_tokenizer
from release_e233 import BASE, competence, design, pins
from serve_e233 import exact_pair_map, indexed_pair_map, read_wire


def model_fixture():
    import torch
    torch.set_num_threads(1)

    class GeneratedDecoder(Decoder):
        def __init__(self):
            self.torch = torch

        def logits(self, batch, mode):
            p = batch.ids[batch.target_rows, batch.target_positions].float() / 12
            return torch.stack((p, -p, torch.zeros_like(p)), dim=1)

    fake = GeneratedDecoder()
    rows = [{"id": j // 2, "candidate": j % 2, "context": [j + 1, j + 2] * (2 + j % 3),
             "target": [0, 1, 2][:1 + j % 3]} for j in range(8)]
    stock = build(torch, rows, 18, 0, "cpu")
    structural_fixture(torch, stock, rows)
    a = indexed_pair_map(rows, fake.evaluate(stock, "full"))
    r = list(reversed(rows[::2])) + rows[1::2]
    b = indexed_pair_map(r, fake.evaluate(build(torch, r, 18, 0, "cpu"), "full"))
    require(exact_pair_map(a, b), "permutation shifts one candidate record under CPU teacher forcing")
    expected, mapped = {}, {}
    for row in rows:
        values = row["context"][-1:] + row["target"][:-1]
        per_token = []
        for predecessor, token in zip(values, row["target"], strict=True):
            x = predecessor / 12
            weights = (x, -x, 0.)
            per_token.append(float(np.logaddexp.reduce(weights) - weights[token]))
        primary = fsum(per_token)
        pair = row["id"], row["candidate"]
        expected[pair] = primary
        mapped[pair] = a[pair][0]
    err = max(abs(expected[k] - mapped[k]) for k in mapped)
    require(err <= 2e-6 and not exact_pair_map({(0, 0): (0., 1)}, {(0, 0): (-0., 1)}),
            "FP32 absolute scalar witness or bitwise comparison failed")
    L = np.array([[2., 3.], [1., 1.], [5., 1.]])
    tok = np.ones_like(L, dtype=int)
    y = np.array([0, 0, 1])
    labels = grade.measure(L, tok, y)
    alt = grade.measure(L[:, ::-1], tok[:, ::-1], 1 - y)
    require(labels["strict_correct"].tolist() == [True, False, True]
            and labels["canonical_first_tie_correct"].tolist() == [True, True, True]
            and alt["canonical_first_tie_correct"].tolist() == [True, False, True]
            and np.array_equal(labels["strict_correct"], alt["strict_correct"])
            and np.array_equal(labels["binary_nll"], alt["binary_nll"])
            and labels["binary_nll"][1] == log(2.0), "strict native/first tie math differs")
    return True


def fake_custody(base, cfg, lock, models, orig):
    role = "calibration"
    n = lock["role_counts"][role]
    token = "a" * 64
    qualifier = deepcopy(orig)
    root = base / "source"
    source = base / "receipt.json"
    role_root = root / role
    (role_root / "reader-private").mkdir(parents=True)
    (role_root / "scorer-private").mkdir()
    run = base / "run"
    run.mkdir()
    a = SimpleNamespace(role=role, source=source, source_root=root, output=base / "grade.json",
                        archive=base / "fake.zip", calibration_file=None, calibration_pin=None)
    native, blind, scorer = [], [], []
    for j in range(n):
        y = "1" if j % 2 else "2"
        sentence = "Generated _ walked home."
        native.append({"qID": f"g{j}", "option1": "A person", "option2": "B person", "sentence": sentence, "answer": y})
        blind.append({"id": j, "options": ["A person", "B person"], "sentence": sentence, "fixed_one_pass_order": "forward"})
        scorer.append({"id": j, "publisher_ordinal": j, "publisher_qid": f"g{j}", "component": str(j)})
    envelope = {"study": lock["source_study"], "role": role, "rows": n}
    p = write(role_root / "reader-private/source.json", {**envelope, "records": blind})
    q = write(role_root / "scorer-private/join.json", {**envelope, "records": scorer})
    qualifier["private_commitments"][role] = {"blind_source_sha256": p, "scorer_join_sha256": q}
    g = b"".join(json.dumps(q).encode() + b"\n" for q in native)
    y = b"".join(q["answer"].encode() + b"\n" for q in native)
    data_member = "fake/train_l.jsonl"
    scorer_member = "fake/train_l-labels.lst"
    with ZipFile(a.archive, "w") as z:
        z.writestr(data_member, g)
        z.writestr(scorer_member, y)
        z.writestr("fake/test.jsonl", b"always deny")
        s = z.getinfo(scorer_member)
    lock = dict(lock, archive_bytes=a.archive.stat().st_size, archive_sha256=digest(a.archive))
    qualifier["member_reads"][role] = {"member": data_member, "scorer_reserved_member": scorer_member,
                                      "scorer_reserved_bytes": len(y), "scorer_reserved_crc32": f"{s.CRC:08x}",
                                      "inflated_sha256": sha256(g).hexdigest(), "rows": n}
    stamp = {"study": lock["study"], "role": role, "tag": BASE}
    meta = {"status": "qualified", "frozen_protocol_pins": pins(), "study": lock["study"], "role": role, "rows": n,
            "requests": 2 * n, "source_qualification_sha256": lock["source_qualification_sha256"],
            "qualified_blind_source_sha256": p, "qualified_scorer_join_sha256": q, "reader_wire_sha256": token,
            "incompatible_source_rows": 0, "gold_role_opened": False, "held_blind_source_opened": False,
            "official_preprocessor_git_blob_sha1": lock["preprocessor_git_blob_sha1"], "exact_prefix_splits": 2 * n,
            "no_truncation_or_special_tokens": True, "shapes": [{"ceil": 64, "rows": 2 * n, "max_target_tokens": 2}],
            "calibration_decision_sha256": None}
    a.source_pin = write(source, meta)
    stamp["role_source_receipt_sha256"] = a.source_pin
    gpu_mem = {"reserved": 1024, "allocated": 768}
    batches = ceil(2 * n / 8)
    adm = write(run / "generated-admission.json", {**stamp, "admitted": True, "native_wire_opened": False,
          "projected_all_in_s": 57., "memory": gpu_mem,
          "generated_causal_and_fp32_likelihood_canary": {"left_pad_and_all_key_positions_exact": True,
                 "future_gold_causal_isolation": True, "full_stock_exact_greedy": True,
                 "projection_checks": {"full": {"logits_dtype": "torch.bfloat16"}}},
          "warmed_shapes": {"64": {"planned_native_batches": batches, "generated_candidate_map_permutation_exact": True,
                                   "generated_B8_same_shape_repeat_exact": True}}})
    scores = [{"id": q, "candidate": c, "suffix_tokens": 2, "suffix_nll": 1. if c == int(native[q]["answer"]) - 1 else 3.}
              for q in range(n) for c in (0, 1)]
    score = write(run / "private-suffix-scores.json", {
        **stamp, "admission_sha256": adm, "frozen_protocol_pins": pins(), "reader_wire_sha256": token,
        "calibration_decision_sha256": None, "runtime": cfg["runtime"], "labels_consumed": False,
        "model_adapter_sha256": models[BASE]["adapter_sha256"], "peak": gpu_mem,
        "timing": {"64": {"batches": batches, "host_total_s": 1.5, "host_max_s": .07, "exact_first_batch_repeats": 1}},
        "candidate_scores": scores})
    term = run / "terminal.json"
    mk = {**stamp, "status": "sealed-complete", "private_score_sha256": score,
          "elapsed_seconds": 4., "labels_consumed": False}
    a.terminal = [(str(term), write(term, mk))]
    bad = run / "failed-terminal.json"
    bad_inputs = [(str(bad), write(bad, dict(mk, status="native-score-stop")))]
    actual = a.terminal
    with patch.object(grade, "design", return_value=(cfg, lock, models, qualifier)), \
         patch.object(grade, "source_gold", side_effect=AssertionError("scorer opened gold before score seals")):
        a.terminal = bad_inputs
        try:
            grade.main(a)
        except ValueError:
            pass
        else:
            raise AssertionError("failed terminal accepted")

    original_open = ZipFile.open
    opened = []
    def permitted(instance, fi, *args, **kwargs):
        require(fi.filename in (data_member, scorer_member), "unsupported original source role or leaderboard opened")
        opened.append(fi.filename)
        return original_open(instance, fi, *args, **kwargs)
    a.terminal = actual
    with patch.object(grade, "design", return_value=(cfg, lock, models, qualifier)), \
         patch.object(ZipFile, "open", permitted), redirect_stdout(StringIO()):
        grade.main(a)
    output = read(a.output)
    require(output["competence"]["passed"] and output["competence"]["untouched_strict_correct"] == 192
            and output["competence"]["invariant_choice_correct"] == 96 and opened == [data_member, scorer_member],
            "complete official scorer fixture did not bind exact native role")
    r = SimpleNamespace(role="held", calibration_file=a.output, calibration_pin=digest(a.output))
    require(competence(r, lock)["competence"]["passed"], "positive synthetic continuation release failed")
    r.calibration_file = base / "negative.json"
    output["competence"]["passed"] = False
    r.calibration_pin = write(r.calibration_file, output)
    with patch.object(material, "open_tokenizer", side_effect=AssertionError("held tokenizer under failed cal match")):
        try:
            material.prepare(r)
        except ValueError:
            pass
        else:
            raise AssertionError("failed continuation gate did not deny upstream held source")
    return True


def independent_native_calibration(a, cfg, lock):
    r = checked(a.calibration / "role-source-receipt.json", a.calibration_pin)
    blind = checked(a.source_root / "calibration/reader-private/source.json", r["qualified_blind_source_sha256"])
    groups = read_wire(a.calibration / "reader-private/wire.json", r, cfg, lock)
    items = {(u["id"], u["candidate"]): u for bucket in groups.values() for u in bucket}
    tok = open_tokenizer(a.tokenizer, cfg)
    for row in blind["records"]:
        start, _, suffix = row["sentence"].partition("_")
        for j, candidate in enumerate(row["options"]):
            context = start + candidate
            tail = " " + suffix.strip()
            i = len(context.rstrip())
            combined = tok.encode(context + tail, add_special_tokens=False).ids
            prefix = tok.encode(context[:i], add_special_tokens=False).ids
            got = items[row["id"], j]
            require(got["context"] == prefix and got["context"] + got["target"] == combined,
                    "independent exact original suffix wire mismatch")
    return {"calibration_cases_verified": len(blind["records"]), "literal_candidate_requests_exact": len(items),
            "source_rows_from_held_or_labels_read": 0, "calibration_pin": a.calibration_pin}


def main(a):
    cfg, lock, models, qual = design()
    if a.calibration:
        outcome = independent_native_calibration(a, cfg, lock)
    else:
        with TemporaryDirectory(prefix="e233-cpu-generated-") as scratch:
            outcome = {"generated_only": True, "hardware_gpu_runs": 0, "native_roles_opened": 0,
                       "cpu_b8_causal_suffix_and_candidate_order_exact": model_fixture(),
                       "seal_and_original_label_sidecar_negative_controls": fake_custody(Path(scratch), cfg, lock, models, qual),
                       "first_tie_and_strict_correctness_fixture": True}
    print("E233 checked source+custody fixture", write(a.output, outcome, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    for arg in ("calibration", "source-root", "tokenizer"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--calibration-pin")
    main(p.parse_args())
