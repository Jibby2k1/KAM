"""Full synthetic three-shard owner audit and preregistered Texas reductions."""

from copy import deepcopy
from hashlib import sha256
from itertools import combinations, permutations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import grade_propagation as grade
import reduce_propagation as reduction
import verify_propagation as check


def opaque(*parts):
    return sha256(repr(parts).encode()).hexdigest()


def synthetic_roster():
    output, labels = [], {}
    orders = tuple(permutations(range(3)))
    for i in range(24):
        case = opaque("county", i)
        target, foil = i % 4, (i+1) % 4
        width = 32 + i % 3
        physical = (target, *(x for x in range(4) if x not in (target, foil)))
        edges, views = [], {}
        for choice_rank, menu in enumerate(orders):
            ids = []
            for assignment, placement in enumerate(orders):
                identifier = opaque("view", i, choice_rank, placement)
                labels[identifier] = (case, assignment, menu, menu.index(placement[0]), target)
                views[identifier] = [0]*width
                ids.append(identifier)
            for a, b in combinations(range(6), 2):
                changed = tuple(sorted(physical[j] for j, (v, w) in enumerate(zip(orders[a], orders[b], strict=True)) if v != w))
                if len(changed) != 2:
                    continue
                left, right = sorted((ids[a], ids[b]))
                kind = "target_swap" if target in changed else "equal_target_swap"
                edges.append(SimpleNamespace(id=opaque("edge", i, left, right), left=left, right=right, kind=kind, changed=changed))
        spans = tuple((2+2*k, 4+2*k) for k in range(4))
        output.append(check.Case(case, target, spans, spans, 18, width-2, width-1, views, tuple(edges), {}))
    return tuple(output), labels


def score(label, confidence=2.):
    scores = [0., 0., 0.]
    scores[label] = float(confidence)
    return {"choice_logits": scores, "top1_token_id": reduction.CHOICES[label]}


def geometry(width, change):
    return {"row_count": width, "changed_rows": int(bool(change)), "frobenius": float(change),
            "radial_cosine": 1. if change else None}


def signed_arms(case, edge, host, donor, labels):
    host_label, donor_label = (labels[identifier][3] for identifier in (host, donor))
    h, d = score(host_label), score(donor_label, 3.)
    out = {}
    for arm, selected in check.arm_slots(case, edge).items():
        width = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in selected)
        early = geometry(width, 1.) | {"outside_exact": True, "issued_exact": True}
        late = {}
        for site in reduction.SITES:
            primary = arm == reduction.TARGET and site == reduction.SITES[0]
            endpoint = d if arm == reduction.TARGET else h
            late[site] = {"corners": {"00": h, "10": endpoint if primary else h,
                                        "01": h if primary else endpoint, "11": endpoint},
                          "late_geometry": {"singleton": geometry(1, int(primary)),
                                            "all_rows": geometry(case.width, int(arm == reduction.TARGET))},
                          "zero_site_exact": not primary}
        out[arm] = {"early_geometry": early, "sites": late}
    return out


def generated_records(shard, labels):
    supports, _ = check.support(shard)
    records = []
    for case in shard:
        stock = [{"id": identifier, "score": score(labels[identifier][3])} for identifier in sorted(case.views)]
        edges = []
        for edge in sorted(case.edges, key=lambda e: e.id):
            outer = {name: signed_arms(case, edge, host, donor, labels) for name, (host, donor) in
                     zip(reduction.HOSTS, ((edge.left, edge.right), (edge.right, edge.left)), strict=True)}
            edges.append({"id": edge.id, "hosts": outer})
        records.append({"id": case.id, "stock": stock, "edges": edges, "support": case.id in supports,
                        "forward_count": 1160 if case.id in supports else 1152})
    return records


def save(path, value):
    data = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(data)
    return sha256(data).hexdigest()


class OwnerGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.labels = synthetic_roster()
        cls.shards = check.split_cases(cls.cases)
        cls.generated = {i: generated_records(items, cls.labels) for i, items in cls.shards.items()}

    def test_six_simultaneous_primary_and_complete_behavior(self):
        merged = {}
        for i, cases in self.shards.items():
            records, fidelity = check.verify_records(cases, self.generated[i])
            self.assertEqual(fidelity["zero_site_checks"], 2304)
            merged.update(records)
        out = reduction.summarize(self.cases, merged, self.labels)
        self.assertEqual(out["decision"], {"sufficiency": True, "necessity": True, "descriptive_only": False})
        self.assertEqual(out["stock"]["full_joint_counties"], 24)
        self.assertEqual(out["baseline"]["early_target_two_way_count"], 864)
        self.assertEqual(out["baseline"]["early_generic_two_way_count"], 0)
        for value in out["primary"].values():
            self.assertEqual(value["mean_native_logits"], 5.)
            self.assertEqual(value["simultaneous_ci95"], [5., 5.])
        target = out["all_signed_target_edges"][reduction.TARGET][reduction.SITES[0]]
        generic = out["all_signed_target_edges"][reduction.GENERIC][reduction.SITES[0]]
        self.assertEqual(target["switches"]["restore_established"]["numerator"], 864)
        self.assertEqual(target["switches"]["conditional_on_established"]["retain_established"]["denominator"], 864)
        self.assertIsNone(generic["switches"]["conditional_on_established"]["retain_established"]["fraction"])
        self.assertEqual(target["option_C_role"]["donor_C"]["directional_views"], 576)
        self.assertEqual(out["by_printed_row"]["1"]["signed_target_edges"][reduction.TARGET][reduction.SITES[0]]["pairs"], 216)
        control = out["equal_target_controls"][reduction.SITES[1]]["01"]
        self.assertEqual(control["joint_two_way_count"], control["pair_denominator"])
        self.assertEqual(control["pair_denominator"], 432)
        self.assertNotIn(self.cases[0].id, json.dumps(out, allow_nan=False))

    def test_donor_disruption_and_wrong_label_distinct_from_restoration(self):
        h, d, foil = score(0), score(1), score(2)
        tied = {"choice_logits": [2., 2., 0.], "top1_token_id": 362}
        check.bf16_words(tied)
        b = geometry(1, 1.)
        left = reduction.directional({"00": h, "10": d, "01": foil, "11": d}, 0, 1, b, {"singleton": b, "all_rows": b})
        right = reduction.directional({"00": h, "10": tied, "01": h, "11": d}, 0, 1, b, {"singleton": b, "all_rows": b})
        result = reduction.switch_counts([(left, right)])
        self.assertEqual(result["established"]["numerator"], 1)
        self.assertEqual(result["restore_established"]["numerator"], 0)
        self.assertEqual(result["disrupt_established"]["numerator"], 1)
        self.assertEqual(result["preserve_from_stock"]["numerator"], 0)
        self.assertEqual(right["corners"]["10"]["strict_choice"], "tie")
        self.assertEqual(left["corners"]["01"]["unrestricted_choice"], "third_choice")

    def test_failed_early_gate_keeps_the_entire_descriptive_roster(self):
        merged = {}
        for i, cases in self.shards.items():
            sample = deepcopy(self.generated[i])
            for record in sample:
                for edge in record["edges"]:
                    for host in edge["hosts"].values():
                        if reduction.TARGET not in host:
                            continue
                        sites = host[reduction.TARGET]["sites"]
                        for site in reduction.SITES:
                            states = sites[site]["corners"]
                            states["11"] = states["00"]
                            if sites[site]["zero_site_exact"]:
                                states["01"] = states["11"]
            records, _ = check.verify_records(cases, sample)
            merged.update(records)
        result = reduction.summarize(self.cases, merged, self.labels)
        self.assertTrue(result["baseline"]["stock_pass"])
        self.assertFalse(result["baseline"]["early_literal_two_way_pass"])
        self.assertEqual(result["primary"]["S_target_colon"]["mean_native_logits"], 5.)
        self.assertEqual(result["decision"], {"sufficiency": False, "necessity": False, "descriptive_only": True})
        self.assertEqual((result["target_pairs"], result["equal_target_pairs"]), (864, 432))

    def test_native_word_corruption_zero_and_missing_hosts_stop(self):
        shard = self.shards[0]
        changed = deepcopy(self.generated[0])
        changed[0]["stock"][0]["score"]["choice_logits"][0] = .3
        with self.assertRaisesRegex(ValueError, "promotion of native BF16"):
            check.verify_records(shard, changed)
        changed = deepcopy(self.generated[0])
        row = changed[0]["edges"][0]
        lane = next(iter(row["hosts"]["left"].values()))
        info = lane["sites"][reduction.SITES[1]]
        info["corners"]["10"] = {"choice_logits": [16., 16., 16.], "top1_token_id": 356}
        with self.assertRaisesRegex(ValueError, "did not collapse both corners"):
            check.verify_records(shard, changed)
        changed = deepcopy(self.generated[0])
        del changed[0]["edges"][0]["hosts"]["right"]
        with self.assertRaisesRegex(ValueError, "missing exact target/control edge or one host direction"):
            check.verify_records(shard, changed)

    def test_scheduler_and_protected_receipts_authenticate_before_labels(self):
        with TemporaryDirectory() as temp:
            raw = {i: str(101+i) for i in check.SHARDS}
            accounting = "\n".join(f"100_{i}|{raw[i]}|COMPLETED|0:0|joel.harley|hpg-rtx6000|cpu=4,gres/gpu=1" for i in check.SHARDS)
            check.accounting_matches(accounting, "100", raw, "joel.harley")
            with self.assertRaisesRegex(ValueError, "accounting does not authenticate"):
                check.accounting_matches(accounting.replace("COMPLETED", "FAILED", 1), "100", raw, "joel.harley")
            native = SimpleNamespace(REFERENCE_PRECISION={"bf16": True}, MODEL_RECEIPT="a"*64,
                                     TOKENIZER_PIN="b"*64, TOKENIZER_CONFIG_PIN="c"*64)
            directory = Path(temp)
            worker_index = []
            for i, cases in self.shards.items():
                _, widths = check.support(cases)
                _, counts = check.verify_records(cases, self.generated[i])
                metadata = {"phase": "blind_propagation", "job_id": raw[i], "array_job_id": "100", "shard_index": i,
                            "families": 8, "views": 288, "target_edges": 288, "equal_edges": 144, "layers": [8,16],
                            "option_token_ids": list(reduction.CHOICES), "protocol_sha256": grade.PROTOCOL,
                            "stage_sha256": grade.NATIVE_STAGE, "source_issuance_sha256": grade.SOURCE_ISSUANCE,
                            "source_wire_sha256": grade.SOURCE_WIRE, "native_helper_sha256": grade.NATIVE_HELPER,
                            "precision": native.REFERENCE_PRECISION, "model_receipt_sha256": native.MODEL_RECEIPT,
                            "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                            "native_forward_count": 9232, "head_reprojection_count": 4, "support_widths": widths,
                            "fidelity": counts, "owner_orientation_opened": False, "confirmation_opened": False,
                            "hidden_states_serialized": False}
                shard = directory / f"propagation-100-{i}"
                shard.mkdir(mode=0o700)
                tape = save(shard/"propagation-tape.private.json", {**metadata, "study": grade.TAPE_STUDY, "records": self.generated[i]})
                safe = save(shard/"propagation-worker.safe.json", {**metadata, "study": grade.WORKER_STUDY, "score_tape_sha256": tape})
                worker_index.append((str(i), raw[i], safe))
            args = SimpleNamespace(array_job="100", worker=worker_index, grade_job="555", worker_account="joel.harley",
                                   native_stage_sha256=grade.NATIVE_STAGE, worker_root=directory,
                                   orientation=directory/"must-not-exist")
            with patch.object(grade.subprocess, "run", return_value=SimpleNamespace(stdout=accounting)):
                records, receipts = grade.authenticate_before_labels(args, native, self.cases)
                self.assertEqual(len(records), 24)
                self.assertEqual(sum(x["native_forward_count"] for x in receipts), 27696)
                corrupted = directory/"propagation-100-2"/"propagation-tape.private.json"
                with corrupted.open("ab") as out:
                    out.write(b" ")
                with self.assertRaisesRegex(ValueError, "independently supplied digest"):
                    grade.authenticate_before_labels(args, native, self.cases)
                self.assertFalse(args.orientation.exists())


if __name__ == "__main__":
    unittest.main()
