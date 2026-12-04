"""Invented custody rows and 24 synthetic score tapes; load only prior public source helpers."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from zipfile import ZipFile

import numpy as np

import project_twowiki_profiles as p


SPEC = REDUCER = CURSOR = SCORE_STAGE = CURSOR_PATH = None


def put(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def dump(path, fields):
    return put(path, SPEC.canon(fields))


def generate_handoffs(first, replica):
    common = {"preflight_sha256": SPEC.PREFLIGHT_SHA256, "selection_lock_sha256": SPEC.SELECTION_LOCK_SHA256,
              "precision_protocol_sha256": SPEC.PRECISION_SHA256}
    wire = {"study": SPEC.WIRE, **common, "option_tokens": [32, 33], "rows": []}
    owner = {"study": SPEC.OWNER, **common, "rows": []}
    comp = []
    for i in range(p.FAMILIES):
        label = "linked" if i % 8 == 0 and len(comp) < 19 else "unlinked"
        if label == "linked":
            comp.append(i)
        opaque = f"{i:064x}"
        order = (i % 2, 1 - i % 2)
        wire["rows"].append({"id": opaque, "presentations": [[2, *([0] * (30 + j)), 3] for j in order]})
        owner["rows"].append({"id": opaque, "family": f"{1000 + i:064x}", "cohort": label, "orders": [
            {"gold_option": slot, "mask": {"gold": [5, 6, 7, 8], "null": [10, 11, 12, 13], "foil": [14, 15, 16, 17]}}
            for slot in order]})
    for folder in (first, replica):
        for suffix in ("worker", "owner"):
            (folder / suffix).mkdir(parents=True, mode=0o700)
        folder.chmod(0o700)
        wire_pin = dump(folder / "worker/wire.private.json", wire)
        owner["wire_sha256"] = wire_pin
        owner_pin = dump(folder / "owner/orientation.private.json", owner)
        hand = {"study": SPEC.HANDOFF, "scope": {"pure_components_before_audit": p.COUNTS,
                                                "pure_components_after_audit": p.COUNTS},
                "preflight_sha256": SPEC.PREFLIGHT_SHA256, "selection_lock_sha256": SPEC.SELECTION_LOCK_SHA256,
                "wire_sha256": wire_pin, "owner_sha256": owner_pin, "model_executed": False,
                "worker_contains_role_or_gold_labels": False}
        hand_pin = dump(folder / "handoff.safe.json", hand)
    return hand, hand_pin, wire, owner


def score_tape(path, widths, owner, distinguishing):
    offsets = np.r_[0, np.cumsum(widths)].astype(np.int32)
    scores = np.zeros((offsets[-1], 4, 4), np.float32)
    means = {name: [] for name in p.COHORTS}
    for i, row in enumerate(owner["rows"]):
        indicators = []
        for j, order in enumerate(row["orders"]):
            start, stop = offsets[2*i + j:2*i + j+2]
            tensor = scores[start:stop]
            slots = order["mask"]
            sign = 1 if order["gold_option"] == 0 else -1
            tensor[slots["gold"], 0, 0] = sign
            tensor[slots["gold"], 3, 2] = -sign
            if row["cohort"] == "linked":
                tensor[slots["gold"], 2, 2] = 1.
            indicators.append(REDUCER.rank_words(tensor[slots["gold"]].reshape(4, 16),
                                                tensor[slots["null"]].reshape(4, 16))[0])
        means[row["cohort"]].append(sum(indicators) / 2)
    scores[0, 0, 0] = distinguishing
    with ZipFile(path, "x") as archive:
        for name, data in (("offsets", offsets), ("scores", scores)):
            buffer = BytesIO()
            np.save(buffer, data, allow_pickle=False)
            archive.writestr(f"{name}.npy", buffer.getvalue())
        for name in ("logits", "top"):
            archive.writestr(f"{name}.npy", b"intentionally invalid NPY; must remain opaque")
    path.chmod(0o600)
    return sha256(path.read_bytes()).hexdigest(), {key: float(np.mean(values)) for key, values in means.items()}


class Fixture(unittest.TestCase):
    def test_complete_generated_native_stage_and_selective_opening(self):
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            first, replica, scored, out = (base / name for name in ("first", "replica", "score", "out"))
            scored.mkdir(mode=0o700)
            handoff, handoff_pin, wire, owner = generate_handoffs(first, replica)
            widths = tuple(len(view) for row in wire["rows"] for view in row["presentations"])
            source_pin = put(scored / "SOURCE.sha256", b"generated score stage\n")
            protocol = base / "protocol.md"
            prot_pin = put(protocol, b"generated proposed protocol\n")
            execution, calibration = base / "execution.safe.json", base / "calibration.safe.json"
            fit_authority = {"fits": {}}
            originals = {name: {"families": number, "trajectories": {}, "contrasts": {}} for name, number in p.COUNTS.items()}
            for rung in originals.values():
                rung["trajectories"]["paired_fits_mean"] = {"skipped": True}
            jobs = {}
            for index, (seed, (child, job, account)) in enumerate(zip(p.SEEDS, p.JOBS, strict=True)):
                folder = scored / f"twowiki-native-{seed}"
                folder.mkdir(mode=0o700)
                report = SPEC.common_receipt(seed, wire, handoff["wire_sha256"], SPEC.NATIVE_PROTOCOL_SHA256, source_pin, widths)
                states, fit_authority["fits"][str(seed)] = {}, {}
                for name in p.COHORTS:
                    originals[name]["trajectories"][str(seed)] = {}
                for arm_i, arm in enumerate(p.ARMS):
                    states[arm], checkpoints = {}, {}
                    for name in p.COHORTS:
                        originals[name]["trajectories"][str(seed)][arm] = {}
                    for age_i, age in enumerate(p.AGES):
                        pin, means = score_tape(folder / f"{arm}-{age}.private.npz", widths, owner, 8*index+4*arm_i+age_i)
                        adapter = checkpoints[str(age)] = f"{seed + arm_i*300 + age:064x}"
                        states[arm][str(age)] = {"adapter_sha256": adapter, "tape_sha256": pin}
                        for name in p.COHORTS:
                            originals[name]["trajectories"][str(seed)][arm][str(age)] = {
                                "gold_vs_null_auc": means[name], "answer_margin": ["discard"], "accuracy": -99}
                    fit_authority["fits"][str(seed)][arm] = {"checkpoints": checkpoints}
                term_pin = dump(folder / "receipt.safe.json", {**report, "job_id": job, "array_job_id": child.split("_")[0],
                                                               "states": states})
                jobs[str(seed)] = {"array_child": child, "job_id_raw": job, "account": account,
                                   "exact_accounting_row_sha256": "e"*64, "reducer_accounting_row_sha256": "f"*64,
                                   "terminal_sha256": term_pin}
            cal_pin = dump(calibration, {"study": SPEC.RESULT, "native_protocol_sha256": SPEC.NATIVE_PROTOCOL_SHA256,
                                         "source_manifest_sha256": source_pin, "handoff_sha256": handoff_pin,
                                         "worker_wire_sha256": handoff["wire_sha256"], "owner_sheet_sha256": handoff["owner_sha256"],
                                         "fit_authority_sha256": SPEC.FIT_AUTHORITY_SHA256, "statistics": originals})
            execution_pin = dump(execution, {"study": "kam-2wiki-native-owner-execution-v1", "source_manifest_sha256": source_pin,
                                             "panel_handoff_sha256": handoff_pin, "native_protocol_sha256": SPEC.NATIVE_PROTOCOL_SHA256,
                                             "result_sha256": cal_pin, "owner_records_exported": False, "fits": jobs})
            args = SimpleNamespace(scored=scored, handoff=(first, replica), execution=execution, calibration=calibration,
                                   protocol=protocol, protocol_sha256=prot_pin, out=out, roster_code=CURSOR_PATH)
            with (patch.multiple(p, PROTOCOL_SHA256=prot_pin, SOURCE_SHA256=source_pin, HANDOFF_SHA256=handoff_pin,
                                 CALIBRATION_SHA256=cal_pin, EXECUTION_SHA256=execution_pin),
                  patch.object(p, "exact_modules", return_value=(SPEC, REDUCER, CURSOR)),
                  patch.object(SPEC, "check_protocol"), patch.object(SPEC, "fit_authority", return_value=fit_authority)):
                requested = []
                native_open = ZipFile.open

                def watched(archive, member, *a, **kw):
                    if archive.mode == "r":
                        requested.append(member)
                    return native_open(archive, member, *a, **kw)

                with patch.object(ZipFile, "open", watched):
                    expected = p.run(args)
                self.assertEqual(requested, ["offsets.npy", "scores.npy"] * 24)
                profiles, strata = p.load_projection(out, expected, protocol_sha256=prot_pin)
                self.assertEqual(profiles.shape, (3, 2, 4, 167, 32))
                np.testing.assert_array_equal(profiles[..., 0], 1.)
                np.testing.assert_array_equal(profiles[..., 16], 0.)
                self.assertEqual(np.count_nonzero(strata == 1), 148)
                with (out / p.PRIVATE).open("ab") as stream:
                    stream.write(b"bad")
                with self.assertRaisesRegex(ValueError, "pinned bytes differ"):
                    p.load_projection(out, expected, protocol_sha256=prot_pin)
                terminal = scored / "twowiki-native-731221/receipt.safe.json"
                terminal.write_bytes(b"bad")
                args.out = base / "should-not-exist"
                with patch.object(p, "score_fields") as unopened:
                    with self.assertRaisesRegex(ValueError, "pinned input bytes differ"):
                        p.run(args)
                    unopened.assert_not_called()
                self.assertFalse(args.out.exists())

    def test_role_calibration_and_width_guards(self):
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            handoff, _, wire, owner = generate_handoffs(base / "a", base / "b")
            _, ids, widths = p.wire_metadata(SPEC.canon(wire), CURSOR.Cursor, SPEC)
            allowed = p.mask_roster(SPEC.canon(owner), CURSOR.Cursor, SPEC, handoff, ids, widths)
            np.testing.assert_array_equal(allowed.ordered_views[:2], [[0, 1], [3, 2]])
            wrong = deepcopy(owner)
            wrong["rows"][0]["orders"][0]["gold_option"] = 1
            with self.assertRaisesRegex(ValueError, "orientation bits"):
                p.mask_roster(SPEC.canon(wrong), CURSOR.Cursor, SPEC, handoff, ids, widths)
            wrong = deepcopy(owner)
            wrong["rows"][0]["orders"][0]["mask"]["gold"].append(10)
            with self.assertRaisesRegex(ValueError, "positions overlap"):
                p.mask_roster(SPEC.canon(wrong), CURSOR.Cursor, SPEC, handoff, ids, widths)
            wrong = deepcopy(owner)
            wrong["rows"][1]["family"] = wrong["rows"][0]["family"]
            with self.assertRaisesRegex(ValueError, "component identity"):
                p.mask_roster(SPEC.canon(wrong), CURSOR.Cursor, SPEC, handoff, ids, widths)
            path = base / "tape.npz"
            pin, _ = score_tape(path, widths, owner, 1)
            with self.assertRaisesRegex(ValueError, "score array precision"):
                p.score_fields(path, pin, (11, *widths[1:]))
            array = np.full((3, 2, 4, 167, 32), 0.5)
            with self.assertRaisesRegex(ValueError, "mean-rank parity"):
                p.verify_calibration(array, allowed.strata, np.full((3, 2, 4, 2), 0.501))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--scored-source", type=Path, required=True)
    parser.add_argument("--roster-code", type=Path, required=True)
    args = parser.parse_args()
    SCORE_STAGE, CURSOR_PATH = args.scored_source, args.roster_code
    SPEC, REDUCER, CURSOR = p.exact_modules(SCORE_STAGE, CURSOR_PATH)
    unittest.main(argv=[__file__])
