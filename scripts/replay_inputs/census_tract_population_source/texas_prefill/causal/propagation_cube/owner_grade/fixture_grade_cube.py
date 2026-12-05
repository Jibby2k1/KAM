"""Generated full-roster cube, finite contrasts and authenticated receipt fixtures."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fixture_grade_partition import protected_json, reference_and_partition
from fixture_grade_propagation import geometry, score, synthetic_roster
import grade_cube as grade
import reduce_cube as analysis
import reduce_propagation as prior
import verify_cube as check
import verify_propagation as previous


def signed_words(margin, home, away):
    return score(away if margin > 0 else home, abs(margin))


def roster():
    old_cases, labels = synthetic_roster()
    cases = tuple(replace(case, prefix_start=103, readout=104, late_sites={prior.SITES[0]: 104, prior.SITES[1]: 97},
                          views={key: [0]*105 for key in case.views}) for case in old_cases)
    older, split_tapes = reference_and_partition(cases, labels)
    partition, current = {}, {}
    for case in cases:
        original, split = older[case.id], split_tapes[case.id]
        new_edge = []
        endpoints = {edge.id: edge for edge in case.edges}
        partition[case.id] = {"edges": {cell["id"]: cell["hosts"] for cell in split["edges"]}}
        for item in split["edges"]:
            edge = endpoints[item["id"]]
            before, hosts = original["edges"][edge.id], {}
            letters = [labels[edge.left][3], labels[edge.right][3]]
            for i, side in enumerate(prior.HOSTS):
                host, donor = letters[i], letters[1-i]
                hosts[side] = {}
                for lane in prior.ARMS:
                    pc = item["hosts"][side][lane]
                    pt = pc["partition"]
                    carried = before[side][lane]["sites"][prior.SITES[0]]["corners"]
                    target = lane == prior.TARGET
                    stock = carried["00"]
                    carried["10"] = signed_words(-1., host, donor) if target else stock
                    if target:
                        pt["late_geometry"]["bridge"] = geometry(6, 1.)
                        pt["zero_region_exact"]["bridge"] = False
                    corners = {key: carried[value] for key, value in check.BY_PROPAGATION.items()}
                    corners.update({key: pt["corners"][value] for key, value in check.BY_PARTITION.items()})
                    corners["101"] = signed_words(1., host, donor) if target else stock
                    corners["110"] = signed_words(prior.signed(corners["010"], host, donor)+2., host, donor) if target else stock
                    hosts[side][lane] = {"early_geometry": pc["early_geometry"], "cube": {"corners": corners,
                        "late_geometry": {"colon": geometry(1, int(target)), **pt["late_geometry"]},
                        "zero_region_exact": {"colon": not target, **pt["zero_region_exact"]}}}
            new_edge.append({"id": edge.id, "hosts": hosts})
        current[case.id] = {"id": case.id, "stock": split["stock"], "edges": new_edge}
    return cases, labels, older, partition, current


def old_workers(first_raw, digit):
    return [{"shard_index": i, "raw_job_id": str(first_raw+i), "worker_receipt_sha256": format(digit+i, "x")*64,
             "worker_tape_sha256": format(digit+i+3, "x")*64} for i in check.SHARDS]


class CubeGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.labels, cls.older, cls.partition, cls.current = roster()
        cls.shards = previous.split_cases(cls.cases)
        cls.old = {"all_signed_target_edges": {prior.TARGET: {prior.SITES[0]: {
            "switches": {"established": {"numerator": 518}}, "asymmetry": {"exact_donor_by_corner": {"01": {"both": 241}}},
        }}}, "equal_target_controls": {"only_prior_reference": True}}
        cls.split = {"prior_full_early_established_pairs": 518, "prior_colon_restored_exact_donor_pairs": 241,
                     "all_edges": {lane: {"mean_effects": {"interaction": 0.}} for lane in prior.ARMS}}

    def rows(self, shard):
        cases = self.shards[shard]
        support, _ = previous.support(cases)
        return [{**self.current[case.id], "support": case.id in support, "forward_count": 1224+8*(case.id in support)} for case in cases]

    def test_finite_abc_effects_and_peer_offset(self):
        corners = {vertex: (2+3*a+5*p-2*b+7*a*p-11*a*b+13*p*b+17*a*p*b)
                   for vertex in analysis.CORNERS for a, p, b in [tuple(map(int, vertex))]}
        expect = {"j_ap_b0": 7, "j_ab_p0": -11, "j_pb_a0": 13, "j_pb_a1": 30, "k": 17}
        self.assertEqual(analysis.effects(corners), expect)
        self.assertEqual(analysis.effects({key: value+73 for key, value in corners.items()}), expect)

    def test_all_counts_and_shared_denominators(self):
        admitted = {}
        for shard in check.SHARDS:
            verified, fidelity = check.verify_records(self.shards[shard], self.rows(shard), self.older, self.partition)
            self.assertEqual([fidelity[key] for key in check.ZERO_KEYS], [576]*3)
            admitted.update(verified)
        out = analysis.summarize(self.cases, admitted, self.older, self.labels, self.old, self.split)
        self.assertEqual(list(out["primary"]), list(analysis.PRIMARY))
        for key, expected in (("j_ap_b0_target", 1), ("j_ab_p0_target_minus_generic", 2), ("j_pb_a0_target", 0)):
            self.assertEqual(out["primary"][key]["mean_native_logits"], expected)
            self.assertEqual(out["primary"][key]["by_direction"], dict(left=expected, right=expected))
        self.assertEqual(out["decision"]["j_ap_b0_target"], "material_positive")
        self.assertEqual(out["decision"]["k_target"], "material_negative")
        target = out["all_edges"][prior.TARGET]["two_way_choice_counts"]
        generic = out["all_edges"][prior.GENERIC]["two_way_choice_counts"]
        self.assertEqual(target["011"]["exact_donor"], analysis.count(241, 864))
        self.assertEqual(target["111"]["exact_donor_on_prior_full_early_switches"], analysis.count(518, 518))
        self.assertEqual(generic["111"]["exact_host_on_prior_full_early_switches"], analysis.count(518, 518))
        self.assertNotIn(self.cases[0].id, json.dumps(out, allow_nan=False))

    def test_material_sign_zero_and_open_equivalence_rules(self):
        examples = ((.25, [.001, .5], "material_positive"), (-.25, [-.5, -.001], "material_negative"),
                    (.30, [0., .5], "unresolved"), (0., [-.25, .245], "unresolved"),
                    (0., [-.24999, .24999], "equivalent"), (.125, [.01, .20], "equivalent"))
        for point, interval, wanted in examples:
            self.assertEqual(analysis.classify(dict(mean_native_logits=point, simultaneous_ci95=interval)), wanted)

    def test_corrupted_faces_region_collapse_and_opaque_order(self):
        shard = 0
        for mode, why in (("100", "prior propagation anchor"), ("010", "prior partition anchor"),
                          ("101", "zero colon region"), ("width", "bank width"), ("missing", "missing one registered")):
            with self.subTest(mode=mode):
                rows = deepcopy(self.rows(shard))
                lanes = rows[0]["edges"][0]["hosts"]["left"]
                vertex = lanes[prior.GENERIC if mode == "101" else prior.TARGET]["cube"]
                if mode == "width":
                    vertex["late_geometry"]["bridge"]["row_count"] += 1
                elif mode == "missing":
                    del vertex["corners"]["110"]
                else:
                    vertex["corners"][mode] = score(0, 32.)
                with self.assertRaisesRegex(ValueError, why):
                    check.verify_records(self.shards[shard], rows, self.older, self.partition)
        rows = self.rows(shard)
        with self.assertRaisesRegex(ValueError, "identity"):
            check.verify_records(self.shards[shard], list(reversed(rows)), self.older, self.partition)

    def test_current_job_and_tape_seals_complete_before_label_boundary(self):
        fake_native = SimpleNamespace(REFERENCE_PRECISION={"bf16": True}, MODEL_RECEIPT="a"*64,
                                      TOKENIZER_PIN="b"*64, TOKENIZER_CONFIG_PIN="c"*64)
        old = {"native_workers": old_workers(801, 1)}
        split = {"native_workers": old_workers(901, 7)}
        records = []
        lines = "\n".join(f"100_{i}|{i+101}|COMPLETED|0:0|joel.harley|hpg-rtx6000|cpu=2,gres/gpu=1" for i in check.SHARDS)
        with TemporaryDirectory() as name:
            root = Path(name)
            args = SimpleNamespace(grade_job="200", array_job="100", worker_account="joel.harley", worker=records,
                                   worker_root=root, orientation=root/"absent", native_stage_sha256="e"*64)
            for i in check.SHARDS:
                cases, rows = self.shards[i], self.rows(i)
                _, fidelity = check.verify_records(cases, rows, self.older, self.partition)
                raw = str(i+101)
                payload = grade.metadata(args, fake_native, i, raw, cases, old["native_workers"][i], split["native_workers"][i])
                directory = root/f"cube-100-{i}"
                directory.mkdir(mode=0o700)
                tape = protected_json(directory/grade.TAPE_NAME, payload | {"study": grade.TAPE_STUDY, "fidelity": fidelity, "records": rows})
                safe = protected_json(directory/grade.RECEIPT_NAME, payload | {"study": grade.WORKER_STUDY, "fidelity": fidelity, "score_tape_sha256": tape})
                records.append((str(i), raw, safe))
            with patch.object(grade.propagation.subprocess, "run", return_value=SimpleNamespace(stdout=lines)):
                admitted, workers = grade.authenticate_current(args, fake_native, self.cases, old, split, self.older, self.partition)
                self.assertEqual(len(admitted), 24)
                self.assertEqual(sum(row["native_forward_count"] for row in workers), 29424)
                changed = deepcopy(split)
                changed["native_workers"][2]["worker_tape_sha256"] = "f"*64
                with self.assertRaisesRegex(ValueError, "predecessor fields"):
                    grade.authenticate_current(args, fake_native, self.cases, old, changed, self.older, self.partition)
                with (root/"cube-100-2"/grade.TAPE_NAME).open("ab") as handle:
                    handle.write(b" ")
                with self.assertRaisesRegex(ValueError, "independently supplied digest"):
                    grade.authenticate_current(args, fake_native, self.cases, old, split, self.older, self.partition)
                self.assertFalse(args.orientation.exists())

    def test_exact_prior_reports_bind_both_studies(self):
        p = grade.propagation
        q = grade.partition
        old = {"native_workers": old_workers(801, 1)}
        split = {"study": q.analysis.STUDY, "grade_job": grade.PARTITION_JOB, "native_array_job": grade.PARTITION_ARRAY,
                 "native_account": "joel.harley", "native_stage_sha256": q.NATIVE_STAGE, "protocol_sha256": q.PROTOCOL,
                 "grade_stage_sha256": grade.PARTITION_GRADE_STAGE, "prior_native_array_job": q.PRIOR_ARRAY,
                 "prior_grade_sha256": q.PRIOR_GRADE, "source_issuance_sha256": p.SOURCE_ISSUANCE, "source_wire_sha256": p.SOURCE_WIRE,
                 "owner_orientation_sha256": p.SOURCE_OWNER, "all_current_and_prior_shards_authenticated_before_labels": True,
                 "confirmation_opened": False, "individual_records_exported": False, "native_workers": old_workers(901, 7)}
        with TemporaryDirectory() as name:
            root = Path(name)
            args = SimpleNamespace(propagation_grade=root/"old.safe.json", propagation_worker_root=root/"propagation",
                                   grade_job="200", partition_grade=root/"partition.safe.json", partition_worker_root=root/"partition")
            digest = protected_json(args.partition_grade, split)
            with patch.object(grade, "PARTITION_GRADE", digest), patch.object(q, "prior_grade", return_value=(old, self.older)) as pre:
                with patch.object(q, "authenticate_before_labels", return_value=(self.partition, split["native_workers"])) as matched:
                    actual = grade.prior_reports(args, None, self.cases)
                    self.assertTrue(pre.called and matched.called)
                    self.assertIs(matched.call_args.args[-1], self.older)
                    self.assertIs(actual[-1], self.partition)
                with patch.object(q, "authenticate_before_labels", return_value=(self.partition, old["native_workers"])):
                    with self.assertRaisesRegex(ValueError, "digest lineage"):
                        grade.prior_reports(args, None, self.cases)

    def test_shell_rejects_invalid_scheduler_or_shard_arguments_before_path_access(self):
        shell = Path(__file__).resolve().with_name("grade_cube.sbatch")
        subprocess.run(["/bin/bash", "-n", str(shell)], check=True)
        env = {"USER": "generated", "SLURM_JOB_ID": "100", "SLURM_JOB_ACCOUNT": "uf-dsi", "SLURM_JOB_PARTITION": "hpg-default",
               "SLURM_SUBMIT_DIR": "/blue/uf-dsi/generated/kam_texas_cube_owner_grade_v1.fixture"}
        args = ["a"*64, "b"*64, "90", "joel.harley", "/blue/uf-dsi/generated/kam_texas_propagation_cube_v1.fixture",
                "0", "90", "c"*64, "1", "91", "d"*64, "2", "92", "e"*64]
        with TemporaryDirectory() as name:
            probe = Path(name)/"realpath"
            probe.write_text("#!/bin/bash\nprintf '%s\\n' 'unexpected-path-check' >&2\nexit 99\n")
            probe.chmod(0o700)
            env["PATH"] = name
            for changed_env, index, replacement in (({"SLURM_JOB_GPUS": "1"}, 2, "90"), ({}, 3, "bala1s"),
                                                     ({}, 5, "1"), ({}, 9, "90"), ({}, 13, "malformed"),
                                                     ({"SLURM_SUBMIT_DIR": "/blue/uf-dsi/generated/alias"}, 2, "90")):
                supplied = args.copy()
                supplied[index] = replacement
                stopped = subprocess.run(["/bin/bash", str(shell), *supplied], env=env | changed_env,
                                         check=False, capture_output=True)
                self.assertEqual((stopped.returncode, stopped.stdout, stopped.stderr), (2, b"", b""))


if __name__ == "__main__":
    unittest.main()
