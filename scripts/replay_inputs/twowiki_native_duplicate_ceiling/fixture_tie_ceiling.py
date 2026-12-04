"""Invented measurements and receipts, using unchanged old score receipt helpers."""
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import native_contract as spec
import numpy as np
import reduce_native_forward as archived

import read_tie_ceiling as reader


def fake_arrays(widths, shift=0):
    offsets = np.concatenate(([0], np.cumsum(widths))).astype(np.int32)
    scores = np.empty((offsets[-1], 4, 4), np.float32)
    for start, width in zip(offsets[:-1], widths, strict=True):
        scores[start:start + width] = np.arange(width, 0, -1, dtype=np.float32)[:, None, None] + shift
    top = np.tile(np.arange(4, dtype=np.int16), (len(widths), 4, 4, 1))
    # Multiple selected members with signed-zero tie entirely inside top four.
    scores[:, 0, :4] -= shift - 2
    scores[:5, 0, 0] = (-0., +0., 3., 2., -1.)
    scores[5:widths[0], 0, 0] = -2
    scores[:5, 0, 1] = (8., 7., 6., 5., 5.)
    scores[5:widths[0], 0, 1] = -2
    top[0, 0, 1, -1] = 4  # Right tied physical row, equally legal.
    scores[:5, 0, 2] = (8., 7., 5., 5., 5.)
    scores[5:widths[0], 0, 2] = -2
    scores[:5, 0, 3] = (9., 9., 7., 6., 6.)
    scores[5:widths[0], 0, 3] = -2
    return {"offsets": offsets, "scores": scores, "top": top}


def file_pin(path):
    return sha256(path.read_bytes()).hexdigest()


def write_npz(path, arrays, *, extra_member=None):
    with ZipFile(path, "x") as archive:
        for name, values in arrays.items():
            handle = BytesIO()
            np.save(handle, values, allow_pickle=False)
            archive.writestr(f"{name}.npy", handle.getvalue())
        # An invalid NPY member would fail if NumPy attempted to parse it.
        archive.writestr("logits.npy", b"This is deliberately not NPY.")
        if extra_member:
            archive.writestr(extra_member, b"Unexpected member")
    path.chmod(0o600)
    return file_pin(path)


def write_file(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return file_pin(path)


class GeneratedTies(unittest.TestCase):
    def test_open_only_npz_whitelist_digest_and_modes(self):
        widths = (11, 12, 13, 14)
        arrays = fake_arrays(widths)
        with TemporaryDirectory() as tmp:
            envelope = Path(tmp) / "tape.npz"
            pin = write_npz(envelope, arrays)
            requested = []
            open_member = ZipFile.open

            def tracked(archive, name, *args, **kwargs):
                requested.append(name)
                return open_member(archive, name, *args, **kwargs)

            with patch.object(ZipFile, "open", tracked):
                admitted = reader.open_score_members(envelope, pin)
            self.assertEqual(requested, ["offsets.npy", "scores.npy", "top.npy"])
            self.assertEqual(set(admitted), set(arrays))
            np.testing.assert_array_equal(admitted["scores"], arrays["scores"])
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                reader.open_score_members(envelope, "a" * 64)
            envelope.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "owner-only ordinary file"):
                reader.open_score_members(envelope, pin)
            extra = Path(tmp) / "extra.npz"
            digest = write_npz(extra, arrays, extra_member="more.npy")
            with self.assertRaisesRegex(ValueError, "member names differ"):
                reader.open_score_members(extra, digest)
            link = Path(tmp) / "link.npz"
            link.symlink_to(envelope)
            with self.assertRaises(OSError):
                reader.open_score_members(link, pin)

    def test_native_selected_tie_and_cutoff_placements(self):
        widths = (11, 12, 13, 14)
        arrays = fake_arrays(widths)
        self.assertTrue(np.signbit(arrays["scores"][0, 0, 0]))
        self.assertFalse(np.signbit(arrays["scores"][1, 0, 0]))
        ties = reader.measure_ties(arrays, widths)
        np.testing.assert_array_equal(ties.redundant[0, 0], [1, 0, 1, 1])
        np.testing.assert_array_equal(ties.cut_tie[0, 0], [False, True, True, True])
        np.testing.assert_array_equal(ties.duplicate_selected_classes[0, 0], [1, 0, 1, 1])
        np.testing.assert_array_equal(ties.redundant_slots_on_cut[0, 0], [0, 0, 1, 0])
        np.testing.assert_array_equal(ties.duplicate_selected_classes_wholly_inside[0, 0], [1, 0, 0, 1])
        aggregate = reader.count_nested({seed: ties for seed in reader.JOBS})
        self.assertEqual(aggregate["pooled"]["families_with_any_selected_score_tie"], 1)
        self.assertEqual(aggregate["pooled"]["head_rows"], 4 * 4 * 4 * 3)
        self.assertEqual(aggregate["pooled"]["redundant_selected_slot_ceiling"], 9)
        self.assertEqual(aggregate["pooled"]["redundant_selected_slot_ceiling_wholly_selected_classes"], 6)
        self.assertEqual(aggregate["pooled"]["head_rows_by_redundant_selected_slot_ceiling"], {"0": 183, "1": 9, "2": 0, "3": 0})
        self.assertEqual(aggregate["by_site"]["7"]["head_rows_with_both_tie_types"], 6)
        self.assertEqual(aggregate["by_fit"]["731211"]["by_site"]["7"]["tied_score_classes_straddling_cutoff"], 3)
        self.assertEqual(aggregate["by_fit"]["731221"]["by_site"]["15"]["tied_score_classes_straddling_cutoff"], 0)

    def test_cutoff_only_can_have_zero_redundant_selected_ceiling(self):
        widths = (11, 12)
        arrays = fake_arrays(widths)
        arrays["scores"][:widths[0], 0, (0, 2, 3)] = np.arange(widths[0], 0, -1, dtype=np.float32)[:, None]
        ties = reader.measure_ties(arrays, widths)
        totals = reader.count_nested({seed: ties for seed in reader.JOBS})
        self.assertEqual(totals["status"], "zero-exact-selected-score-redundancy-ceiling")
        self.assertEqual(totals["pooled"]["families_with_any_cutoff_tie"], 1)
        self.assertEqual(totals["pooled"]["head_rows_with_cutoff_tie"], 3)

    def test_exact_ceiling_can_reach_three_and_split_between_score_classes(self):
        widths = (11, 12)
        arrays = fake_arrays(widths)
        arrays["scores"][:6, 0, 0] = (3., 3., 3., 3., 3., 2.)
        arrays["scores"][:6, 0, 3] = (3., 3., 2., 2., 2., 1.)
        ties = reader.measure_ties(arrays, widths)
        self.assertEqual(ties.redundant[0, 0, 0], 3)
        self.assertEqual(ties.redundant_slots_on_cut[0, 0, 0], 3)
        self.assertEqual(ties.duplicate_selected_classes[0, 0, 0], 1)
        self.assertEqual(ties.redundant[0, 0, 3], 2)
        self.assertEqual(ties.redundant_slots_on_cut[0, 0, 3], 1)
        self.assertEqual(ties.duplicate_selected_classes[0, 0, 3], 2)
        self.assertEqual(ties.duplicate_selected_classes_wholly_inside[0, 0, 3], 1)

    def test_invalid_precision_repeat_or_nonmaximal_selection(self):
        widths = (11, 12)
        arrays = fake_arrays(widths)
        with self.assertRaisesRegex(ValueError, "widths out of bounds"):
            reader.physical_widths({**arrays, "offsets": np.array([0, 10, 23], dtype=np.int32)}, 2)
        with self.assertRaisesRegex(ValueError, "shortlist shape"):
            reader.measure_ties({**arrays, "scores": arrays["scores"].astype(np.float64)}, widths)
        bad = arrays["top"].copy()
        bad[0, 0, 0, -1] = 0
        with self.assertRaisesRegex(ValueError, "illegal or repeated"):
            reader.measure_ties({**arrays, "top": bad}, widths)
        bad[0, 0, 0, -1] = 7
        with self.assertRaisesRegex(ValueError, "maximality"):
            reader.measure_ties({**arrays, "top": bad}, widths)

    def test_all_three_generated_terminal_rosters_before_tie_output(self):
        widths = (11, 12) * reader.FAMILIES
        with TemporaryDirectory() as tmp, ExitStack() as context:
            stage, left, right = (Path(tmp) / name for name in ("score-source", "build-1", "build-2"))
            for folder in (stage, left, right):
                folder.mkdir(mode=0o700)
            source_pin = write_file(stage / "SOURCE.sha256", b"invented source stage\n")
            protocol = Path(tmp) / "prospect.md"
            protocol_pin = write_file(protocol, b"invented preregistration\n")
            handoff = {
                "study": spec.HANDOFF, "wire_sha256": "c" * 64, "owner_sha256": "d" * 64,
                "scope": {"pure_components_before_audit": spec.FROZEN_COUNTS,
                          "pure_components_after_audit": spec.FROZEN_COUNTS},
                "preflight_sha256": spec.PREFLIGHT_SHA256, "selection_lock_sha256": spec.SELECTION_LOCK_SHA256,
                "model_executed": False, "worker_contains_role_or_gold_labels": False,
            }
            handoff_pin = write_file(left / "handoff.safe.json", spec.canon(handoff))
            write_file(right / "handoff.safe.json", spec.canon(handoff))
            execution = {"study": reader.EXECUTION_STUDY, "source_manifest_sha256": source_pin,
                         "panel_handoff_sha256": handoff_pin, "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256,
                         "result_sha256": reader.EARLIER_GRADE_SHA256, "owner_records_exported": False, "fits": {}}
            authority = {"fits": {}}
            for seed, (selector, raw_job, account) in reader.JOBS.items():
                folder = stage / f"twowiki-native-{seed}"
                folder.mkdir(mode=0o700)
                checkpoint = {arm: {"checkpoints": {str(age): "a" * 64 for age in spec.AGES}}
                              for arm in spec.ARMS}
                authority["fits"][str(seed)] = checkpoint
                report = spec.common_receipt(seed, handoff, handoff["wire_sha256"], spec.NATIVE_PROTOCOL_SHA256,
                                             source_pin, widths)
                report["job_id"], report["array_job_id"] = raw_job, selector.split("_")[0]
                states = {arm: {age: {"adapter_sha256": adapter, "tape_sha256": "b" * 64}
                                for age, adapter in line["checkpoints"].items()}
                          for arm, line in checkpoint.items()}
                states[reader.ARM][str(reader.AGE)]["tape_sha256"] = write_npz(
                    folder / f"{reader.ARM}-{reader.AGE}.private.npz", fake_arrays(widths, seed % 17)
                )
                report["states"] = states
                terminal_pin = write_file(folder / "receipt.safe.json", spec.canon(report))
                execution["fits"][str(seed)] = {"array_child": selector, "job_id_raw": raw_job, "account": account,
                                                 "terminal_sha256": terminal_pin, "exact_accounting_row_sha256": "e" * 64,
                                                 "reducer_accounting_row_sha256": "f" * 64}
            execution_path = Path(tmp) / "metadata.safe.json"
            execution_pin = write_file(execution_path, spec.canon(execution))
            context.enter_context(patch.object(reader, "_stage_helpers", return_value=(spec, archived)))
            context.enter_context(patch.multiple(reader, SOURCE_SHA256=source_pin, HANDOFF_SHA256=handoff_pin,
                                                EXECUTION_SHA256=execution_pin))
            context.enter_context(patch.object(spec, "check_protocol"))
            context.enter_context(patch.object(spec, "fit_authority", return_value=authority))
            result = reader.reduce(stage, (left, right), execution_path, protocol, protocol_pin)
            self.assertFalse(result["answer_arrays_deserialized"])
            self.assertFalse(result["answer_orientations_opened"])
            self.assertFalse(result["token_wire_opened"])
            self.assertEqual(result["pooled"]["head_rows"], 16032)
            self.assertEqual(result["pooled"]["families"], reader.FAMILIES)
            self.assertEqual(result["pooled"]["redundant_selected_slot_ceiling"], 9)
            arguments = (stage, (left, right), execution_path, protocol, protocol_pin)
            with patch.object(archived, "verify_report", side_effect=ValueError("fidelity mismatch")):
                with patch.object(reader, "measure_ties") as measured:
                    with self.assertRaisesRegex(ValueError, "fidelity mismatch"):
                        reader.reduce(*arguments)
                    measured.assert_not_called()
            write_file(stage / "twowiki-native-731221/receipt.safe.json", b"{}\n")
            with patch.object(reader, "open_score_members") as arrays:
                with self.assertRaisesRegex(ValueError, "failed its SHA-256"):
                    reader.reduce(*arguments)
                arrays.assert_not_called()


if __name__ == "__main__":
    unittest.main()
