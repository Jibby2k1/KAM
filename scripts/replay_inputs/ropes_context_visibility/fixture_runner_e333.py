"""Generated-only E333 runner and timing-only admission checks against sealed ancestors."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

# macOS's fixture-only Python may predate file_digest and zip(strict=True). No
# model or NumPy math is needed to call the actual ancestry and admission code.
if not hasattr(hashlib, "file_digest"):
    def file_digest(stream, algorithm):
        hasher = hashlib.new(algorithm)
        for chunk in iter(lambda: stream.read(65536), b""):
            hasher.update(chunk)
        return hasher

    hashlib.file_digest = file_digest

try:
    import numpy
except ModuleNotFoundError:
    sys.modules["numpy"] = ModuleType("numpy")

import run_e333 as study


if sys.version_info < (3, 10):
    def strict_zip(*sequences, strict=False):
        if not strict:
            return zip(*sequences)
        absent = object()

        def checked():
            for row in zip_longest(*sequences, fillvalue=absent):
                if any(item is absent for item in row):
                    raise ValueError("generated zip length mismatch")
                yield row

        return checked()

    study.zip = strict_zip


class RunnerFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = study.HERE.parent
        cls.original, cls.grade = study.load_parent(
            root / "ropes_context_visibility_e324" / "stage-v1")
        baseline = root / "ropes_standard_dev_e314" / "stage-v2"
        cls.grade.inherited(baseline)
        cls.original.open_parent(baseline)
        import common_e314 as common
        cls.common = common
        cls.cfg = common.plan()
        cls.frozen_assignments = common.assignments(cls.cfg)
        cls.widths = [40 + i % 7 if i % 29 else 422 for i in range(cls.cfg["scopes"]["dev_rows"])]
        cls.source = {"geometry": common.geometry(cls.widths, 8), "blind_wire_sha256": "1" * 64}
        assert cls.source["geometry"]["full_batches"] == 211

    def setUp(self):
        tmp = TemporaryDirectory(dir=study.HERE)
        self.addCleanup(tmp.cleanup)
        self.scratch = Path(tmp.name)

    def probe(self, for_split=True, overrides=None):
        flags = {key: True for key in self.grade.ADMISSION_PARITY_FLAGS}
        maxima = {
            "full": 1.45, "hide-background": 1.55, "hide-situation": 1.41, "hide-both": 1.39,
        }
        if not for_split:
            maxima = {role: seconds / 2 for role, seconds in maxima.items()}
        clocks = {role: [seconds * 0.91, seconds] for role, seconds in maxima.items()}
        values = {**flags, "go": not for_split, "original_geometry": self.source["geometry"],
                  "native_wire_opened_before_admission": False,
                  "generated_input_widths": [41, 42, 43, 42, 41, 49, 43, 48],
                  "forced_by_mode_s": clocks, "preflight_elapsed_s": 31.0,
                  "memory": {"peak_allocated_bytes": 1 << 30, "peak_reserved_bytes": 2 << 30}}
        values["projection_s"] = self.recompute(values, self.grade.MODES)
        return values if overrides is None else {**values, **overrides}

    @staticmethod
    def numbers_document(path, document):
        # Permit malformed adversarial values such as Infinity in synthetic old receipts.
        path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
        return study.digest(path)

    def recompute(self, values, modes):
        # Independent shape/result calculation using the registered constants.
        maxima = [max(values["forced_by_mode_s"][mode]) for mode in modes]
        return 70.0 + values["preflight_elapsed_s"] + sum(maxima) * (211 * 6 / 5)

    def old_slot(self, directory, number, split, *, timing_changes=None, terminal_changes=None,
                 no_seal=False):
        folder = directory / f"run-{number:02}"
        folder.mkdir(exist_ok=True)
        key = self.common.model_key(self.frozen_assignments[number])
        fields = self.grade.expected_binding(key)
        timing = folder / "timing-admission.json"
        timing_sha = self.numbers_document(timing, {**fields, **self.probe(split, timing_changes)})
        terminal = {**fields, "timing_admission_sha256": timing_sha, "gold_accessed": False}
        if split:
            terminal.update({"native_wire_opened": False, "status": "generated-admission-stop"})
        else:
            payload_sha = self.numbers_document(folder / "predictions.json", {"generated_fixture_only": True})
            terminal.update({"status": "complete", "rows": self.cfg["scopes"]["dev_rows"],
                             "output_sha256": payload_sha})
        terminal.update(terminal_changes or {})
        if not no_seal:
            self.numbers_document(folder / "terminal.json", terminal)
        return folder

    def roster(self, name, split_slots):
        root = self.scratch / name
        root.mkdir()
        for index in range(7):
            self.old_slot(root, index, index in split_slots)
        return root

    def test_each_real_assignment_can_be_the_only_timing_stop(self):
        for chosen in range(7):
            with self.subTest(slot=chosen):
                work = self.roster(f"one-{chosen}", {chosen})
                got = study.selection(work, self.grade, self.cfg, self.source)
                self.assertEqual(list(got), list(range(7)))
                for number, item in got.items():
                    self.assertEqual(item["kind"], "split" if number == chosen else "reuse")
                    self.assertEqual(item["model_key"], self.common.model_key(self.frozen_assignments[number]))
                    self.assertEqual(item["terminal_sha256"],
                                     study.digest(work / f"run-{number:02}" / "terminal.json"))
        for split in ({0, 2, 5}, set(range(7))):
            work = self.roster(f"mixed-{len(split)}", split)
            got = study.selection(work, self.grade, self.cfg, self.source)
            self.assertEqual({i for i, row in got.items() if row["kind"] == "split"}, split)
        with self.assertRaisesRegex(ValueError, "No supported E324 split"):
            study.selection(self.roster("reuse-only", set()), self.grade, self.cfg, self.source)

    def test_only_exact_generated_projection_stop_qualifies(self):
        valid = self.probe()
        self.assertGreater(valid["projection_s"], 1480)
        corruptions = [
            *[(flag, {flag: False}) for flag in sorted(self.grade.ADMISSION_PARITY_FLAGS)],
            ("wire-open", {"native_wire_opened_before_admission": True}),
            ("bad-memory", {"memory": {"peak_allocated_bytes": 9, "peak_reserved_bytes": 8}}),
            ("oom", {"memory": {"peak_allocated_bytes": 1, "peak_reserved_bytes": (80 << 30) + 1}}),
            ("projection-arithmetic", {"projection_s": valid["projection_s"] + 1.0}),
            ("ceiling-not-exceeded", {"projection_s": 1480.0}),
            ("nonfinite-projection", {"projection_s": float("inf")}),
            ("finite-factor-overflow", {"projection_s": float("inf"),
                "forced_by_mode_s": {role: [1e308, 1e308] for role in self.grade.MODES}}),
            ("nonpositive-time", {"forced_by_mode_s": {**valid["forced_by_mode_s"], "full": [0.0, 1.45]}}),
            ("width-bool", {"generated_input_widths": [True, 11, 12, 13, 14, 15, 16, 17]}),
            ("bad-geometry", {"original_geometry": {**self.source["geometry"], "full_batches": 210}}),
            ("nonbool-go", {"go": 0}),
            ("unregistered-fields", {"could_be_gold": False}),
            ("wrong-model-key", {"model_key": "different"}),
            ("wrong-source-seal", {"source_receipt_sha256": "8" * 64}),
        ]
        for index, (label, changes) in enumerate(corruptions):
            with self.subTest(label=label):
                work = self.roster(f"timing-{index}", {3})
                self.old_slot(work, 3, True, timing_changes=changes)
                with self.assertRaises(ValueError):
                    study.selection(work, self.grade, self.cfg, self.source)

    def test_ancestors_and_predecessor_integrity(self):
        faults = (
            {"native_wire_opened": True}, {"gold_accessed": True}, {"timing_admission_sha256": "9" * 64},
            {"status": "native-output-integrity-failure"}, {"protocol_sha256": "7" * 64},
        )
        for index, fault in enumerate(faults):
            work = self.roster(f"term-{index}", {4})
            self.old_slot(work, 4, True, terminal_changes=fault)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                study.selection(work, self.grade, self.cfg, self.source)
        for name in ("predictions.json", "masked_geometry.json"):
            work = self.roster(f"artifact-{name}", {4})
            (work / "run-04" / name).write_text("{}")
            with self.subTest(sidecar=name), self.assertRaises(ValueError):
                study.selection(work, self.grade, self.cfg, self.source)
        work = self.roster("missing", {4})
        (work / "run-06" / "terminal.json").unlink()
        with self.assertRaises(FileNotFoundError):
            study.selection(work, self.grade, self.cfg, self.source)
        work = self.roster("extra", {4})
        (work / "run-07").mkdir()
        with self.assertRaisesRegex(ValueError, "All original"):
            study.selection(work, self.grade, self.cfg, self.source)

    def test_projection_and_mode_partition(self):
        probe = self.probe()
        study.verify_probe(self.grade, probe, self.source)
        self.assertEqual([*study.PHASES[0], *study.PHASES[1]],
                         ["full", "hide-both", "hide-background", "hide-situation"])
        projected = [study.phase_projection(probe, self.source, phase) for phase in study.PHASES]
        self.assertAlmostEqual(projected[0], 820.088)
        self.assertAlmostEqual(projected[1], 850.472)
        self.assertAlmostEqual(sum(projected) - 101, probe["projection_s"])
        self.assertTrue(all(p < study.PROJECTED_CAP for p in projected))
        for index in range(14):
            slot, phase = divmod(index, 2)
            prior = {"model_key": self.common.model_key(self.frozen_assignments[slot]),
                     "terminal_sha256": hashlib.sha256(bytes((slot,))).hexdigest()}
            ids = study.native_identity(slot, phase, prior, self.original.SOURCE_PIN)
            self.assertEqual(ids["phase"], phase)
            self.assertEqual(ids["predecessor_terminal_sha256"], prior["terminal_sha256"])
            self.assertEqual(ids["model_key"], prior["model_key"])
            self.assertEqual(ids["source_receipt_sha256"], self.original.SOURCE_PIN)
            self.assertNotIn("gold_sha256", ids)

    def install_run(self, context, probe, *, resource=None, change_first_repeat=False):
        cfg, common, orig = self.cfg, self.common, self.original
        class FakeTokenizer:
            pad_token_id = 0
            def __len__(self):
                return 512
        tokenizer = FakeTokenizer()
        model_shutdown = []
        stack = SimpleNamespace(close=lambda: model_shutdown.append(True))
        load = SimpleNamespace(load_checkpoint=lambda *_: (object(), tokenizer, stack, {"adapter_sha256": "2" * 64}))
        old_reader = SimpleNamespace(generate=None, mixed_precision=None, pad=None)
        engine = SimpleNamespace(authenticate_loaded=lambda *_: [101, 102], generated=None,
                                 memory=lambda _: resource or probe["memory"], require_runtime=lambda *_: None)
        torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None))
        fake_imports = {"eval_kam_adapter_preservation": load, "eval_kam_pretrained": old_reader,
                        "runner_e314": engine, "torch": torch}
        context.enter_context(patch.dict(sys.modules, fake_imports))
        context.enter_context(patch.object(common, "validate_tok", return_value=None))
        context.enter_context(patch.object(common, "pins", return_value={common.model_key(a): None for a in self.frozen_assignments}))
        context.enter_context(patch.object(orig, "combined_preflight", return_value=probe))
        masks = [((3, 4), (7,))] * len(self.widths)
        context.enter_context(patch.object(orig, "safe_source_geometry", return_value=(masks, {})))
        decodes = []
        def decode(rows, hidden, *_):
            decodes.append((tuple(map(len, rows)), tuple(hidden)))
            generated_answer = "fixture upset" if change_first_repeat and len(decodes) == 2 else "fixture"
            return [(generated_answer, (99,), "eos") for _ in rows], 0.125
        context.enter_context(patch.object(orig, "batch_decode", side_effect=decode))
        return model_shutdown, decodes

    def run_setup(self):
        roster = self.roster("phase-prior", {1})
        chosen = study.selection(roster, self.grade, self.cfg, self.source)
        blind = self.scratch / "reader-fixture"
        blind.mkdir()
        (blind / "source-receipt.json").write_text('{"generated_fixture_only":true}')
        rows = [{"ordinal": i, "tokens": [99] * width} for i, width in enumerate(self.widths)]
        wire = blind / "blind-wire.json"
        pin = self.numbers_document(wire, rows)
        source = {**self.source, "blind_wire_sha256": pin}
        args = SimpleNamespace(work=self.scratch, inference=blind, model_root=self.scratch / "no-real-model")
        return args, chosen, source, wire

    def test_both_phases_reuse_exact_schema_and_only_designated_modes(self):
        args, chosen, source, _ = self.run_setup()
        for phase in (0, 1):
            args.index = 2 + phase
            with ExitStack() as context:
                shutdown, decodes = self.install_run(context, self.probe())
                study.run(args, self.original, self.grade, self.cfg, source, chosen)
            self.assertEqual(shutdown, [True])
            self.assertEqual(len(decodes), 2 * 212)
            for slot, mode in enumerate(study.PHASES[phase]):
                allowed_hidden = {"full": (), "hide-background": (3, 4),
                                  "hide-situation": (7,), "hide-both": (3, 4, 7)}[mode]
                self.assertTrue(all(all(row == allowed_hidden for row in visible)
                                    for _, visible in decodes[slot * 212:(slot + 1) * 212]))
                self.assertEqual(decodes[slot * 212], decodes[slot * 212 + 1])
            where = self.scratch / f"run-01-phase-{phase}"
            timing, out, term = (self.common.read(where / name) for name in
                                 ("timing-admission.json", "predictions.json", "terminal.json"))
            assert term["status"] == "complete"
            self.assertTrue(timing["go"])
            self.assertFalse(timing["native_wire_opened_before_admission"])
            self.assertEqual(timing["phase_modes"], list(study.PHASES[phase]))
            self.assertEqual(set(out["modes"]), set(timing["phase_modes"]))
            self.assertEqual(out["phase"], term["phase"])
            self.assertEqual(out["eos_ids"], [101, 102])
            self.assertEqual(out["source_wire_sha256"], source["blind_wire_sha256"])
            self.assertEqual(timing["predecessor_terminal_sha256"], chosen[1]["terminal_sha256"])
            self.assertEqual(term["output_sha256"], study.digest(where / "predictions.json"))
            self.assertEqual(term["timing_admission_sha256"], study.digest(where / "timing-admission.json"))
            self.assertNotIn("blind_wire_sha256", timing)
            self.assertNotIn("phase_modes", term)
            for lane in out["modes"].values():
                self.assertEqual(len(lane["native_batch_seconds"]), 211)
                self.assertEqual(lane["rows"][-1]["ordinal"], 1687)

    def test_phase_refusal_before_wire_and_no_partial_seal_after_failure(self):
        args, chosen, source, wire = self.run_setup()
        args.index = 2
        high = self.probe()
        high["forced_by_mode_s"]["full"] = [2.0, 2.1]
        high["projection_s"] = self.recompute(high, self.grade.MODES)
        failcases = [
            ("refused projection", high, None, False, False),
            ("generated parity", self.probe(overrides={"generated_full_parity": False}), None, False, False),
            ("wire digest", self.probe(), None, False, True),
            ("runtime memory", self.probe(), {"peak_allocated_bytes": 9, "peak_reserved_bytes": 8}, False, False),
            ("first-batch integrity", self.probe(), None, True, False),
        ]
        for index, (label, probe, memory, repeat_changed, invalid_wire) in enumerate(failcases):
            args.work = self.scratch / f"blocked-{index}"
            args.work.mkdir()
            bad_source = {**source, "blind_wire_sha256": "3" * 64 if invalid_wire else source["blind_wire_sha256"]}
            with self.subTest(label=label), ExitStack() as context:
                shutdown, decodes = self.install_run(
                    context, probe, resource=memory, change_first_repeat=repeat_changed)
                spy_check = context.enter_context(patch.object(self.common, "check", wraps=self.common.check))
                with self.assertRaises(ValueError):
                    study.run(args, self.original, self.grade, self.cfg, bad_source, chosen)
                paths = [call.args[0] for call in spy_check.call_args_list]
                if label in ("refused projection", "generated parity"):
                    self.assertNotIn(wire, paths)
                elif label == "wire digest":
                    self.assertIn(wire, paths)
                    self.assertEqual(decodes, [])
                self.assertEqual(shutdown, [True])
            where = args.work / "run-01-phase-0"
            self.assertFalse((where / "terminal.json").exists())
            self.assertFalse((where / "predictions.json").exists())


if __name__ == "__main__":
    unittest.main()
