"""Generated checks of the complete paired KL array, replay and custody ABI."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import gold_kl_custody as native
import grade_gold_kl as owner
import grade_owner as prior
import reduce_gold_kl as analysis
import scoring_role as custody


BAND = tuple(analysis.BANDS[(i // 12)] for i in range(24))


def data():
    values = np.zeros((24, 3, 2, 3, 2, 4), dtype=np.float64)
    mass = np.full((24, 3, 2), .4)
    for i, seed, route, category, sign in np.ndindex(values.shape[:-1]):
        gold, other = .002, .004
        if category == 1:
            small = .004+.00008*i+.0005*seed+.001*sign
            large = .023+.00008*i+.0005*seed+.001*sign
            g_extra, o_extra = (small, large) if route == 0 else (large, small)
            gold, other = gold+g_extra, other+o_extra
        elif category == 0:
            gold, other = .009, .031
        values[i, seed, route, category, sign] = (gold+other, gold, other, other/.4)
    return values, mass


def scalar_fixture():
    values, mass = data()
    old_receipts, old_tapes, new_receipts, new_tapes = [], [], [], []
    physics = {name: {"frobenius": .05, "weight_sha256": sha256(name.encode()).hexdigest()} for name in native.EDITS}
    for s, route in np.ndindex((3, 2)):
        identity = {"seed": analysis.SEEDS[s], "route": analysis.ROUTES[route], "stock_weight_sha256": "b"*64, "physical_replay": physics}
        old, current = [], []
        lengths = []
        max_error = 0.
        for i, width in enumerate(BAND):
            key = {"id": sha256(str(i).encode()).hexdigest(), "width_band": width}
            length = i % 7 + 1
            lengths.append(length)
            old_edits, edits, replay = {}, {}, {}
            for j, (d, g) in enumerate(np.ndindex((3, 2))):
                name = native.EDITS[j]
                components = [float(number) for number in values[i, s, route, d, g]]
                total = components[0]
                reevaluated = total+(1e-13 if i == 0 and j == 0 else 0.)
                error = abs(reevaluated-total)
                max_error = max(max_error, error)
                old_edits[name] = {"nll": [1., 2., 1.75], "removed_kl": total}
                edits[name] = dict(zip(analysis.COMPONENTS, components, strict=True)) | {
                    "old_kl_absolute_error": error, "max_token_closure_error": 0.}
                replay[name] = {"nll": 1.75, "old_implementation_kl": reevaluated}
            old.append(key | {"stock": [1., 2., 2.25], "untouched": [1., 2., 2.], "edits": old_edits})
            current.append(key | {"stock_other_mass": float(mass[i, s, route]), "target_tokens": length, "edits": edits,
                                  "replay": {"stock_nll": 2.25, "untouched_nll": 2., "edits": replay}})
        payload_old = identity | {"technical": {"canary_prompt_widths": [3000, 6000]}}
        payload_new = identity | {"technical": {"stock_canary_prompt_widths": [3000, 6000], "answer_token_rows": sum(lengths),
            "archived_whole_kl_words_exact": 143, "max_archived_kl_replay_error": max_error, "max_per_token_chain_closure_error": 0.}}
        old_receipts.append(payload_old | {"study": prior.WORKER, "tape_sha256": "e"*64})
        new_receipts.append(payload_new | {"study": native.WORKER, "tape_sha256": "f"*64})
        old_tapes.append(json.dumps(payload_old | {"study": prior.TAPE, "records": old}).encode())
        new_tapes.append(json.dumps(payload_new | {"study": native.TAPE, "records": current}).encode())
    return old_receipts, old_tapes, new_receipts, new_tapes


class KlGradeTests(unittest.TestCase):
    def test_pairing_and_sign_seed_width_estimates_are_exact(self):
        values, mass = data()
        out = analysis.grade(values, mass, BAND)
        terms = out["contrasts_protected_minus_sham"]
        self.assertEqual(out["decision"], {"top4-odd": "weighted_other_contribution", "top4-silu": "gold_event_contribution"})
        self.assertEqual(out["articles_by_width"], {"2k-4k": 12, "4k-8k": 12})
        self.assertEqual(out["bootstrap"]["family"], list(analysis.PRIMARY))
        result = terms["top4-odd"]["weighted_other_kl"]
        self.assertAlmostEqual(result["mean"], .023+.00008*11.5+.0005+.0005)
        self.assertAlmostEqual(result["by_width"]["4k-8k"]-result["by_width"]["2k-4k"], 12*.00008)
        self.assertAlmostEqual(result["by_seed"]["731221"]-result["by_seed"]["731201"], .001)
        self.assertAlmostEqual(result["by_sign"]["minus"]-result["by_sign"]["plus"], .001)
        self.assertAlmostEqual(out["descriptive_by_route"]["top4-odd"]["stock_other_probability"]["mean"], .4)
        self.assertEqual(analysis.grade(values, mass, BAND), out)

    def test_complete_replay_all_six_slots_and_equal_article_weight(self):
        order, lengths, actual, mass, old_kl = owner.reconcile(*scalar_fixture())
        expect, expected_mass = data()
        self.assertEqual(tuple(width for _, width in order), BAND)
        self.assertEqual(lengths[:8], (1, 2, 3, 4, 5, 6, 7, 1))
        np.testing.assert_array_equal(actual, expect)
        np.testing.assert_array_equal(mass, expected_mass)
        np.testing.assert_array_equal(old_kl, expect[..., 0])
        known = analysis.grade(actual, mass, BAND)["contrasts_protected_minus_sham"]["top4-odd"]["total_kl"]["mean"]
        by_article = (expect[:, :, 0, 1, :, 0]-expect[:, :, 0, 2, :, 0]).mean(axis=(1, 2))
        self.assertAlmostEqual(known, by_article.mean())
        self.assertNotAlmostEqual(known, np.average(by_article, weights=lengths))

    def test_scalar_replay_bad_words_bands_arithmetic_and_order(self):
        for kind, expected in (("nll", "edit NLL"), ("kl", "KL replay exceeds tolerance"),
                               ("chain", "native gold/other KL chain"), ("width", "opaque order"), ("tape", "differs from exact worker")):
            with self.subTest(kind=kind):
                old_r, old_t, new_r, new_t = scalar_fixture()
                payload = json.loads(new_t[-1])
                leaf = payload["records"][0]
                if kind == "nll":
                    leaf["replay"]["edits"][native.EDITS[-1]]["nll"] += 1e-15
                elif kind == "kl":
                    leaf["replay"]["edits"][native.EDITS[-1]]["old_implementation_kl"] += 1e-7
                elif kind == "chain":
                    leaf["edits"][native.EDITS[-1]]["gold_event_kl"] += 1e-5
                elif kind == "width":
                    leaf["width_band"] = "4k-8k"
                else:
                    payload["technical"]["answer_token_rows"] += 1
                new_t[-1] = json.dumps(payload).encode()
                with self.assertRaisesRegex(ValueError, expected):
                    owner.reconcile(old_r, old_t, new_r, new_t)

    def test_strict_gate_boundary_and_incomplete_population(self):
        def family(*intervals):
            return {key: {"simultaneous_paired_ci95": limit} for key, limit in zip(analysis.EFFECTS, intervals, strict=True)}
        self.assertEqual(analysis.concentration(family([.01,.3],[-.04,.03],[.05,.2],[0.,.1])), "unresolved")
        self.assertEqual(analysis.concentration(family([.01,.3],[.05,.2],[-.04,.03],[-.14,0.])), "unresolved")
        values, mass = data()
        with self.assertRaisesRegex(ValueError, "both complete"):
            analysis.grade(values, mass, ["2k-4k"]*24)
        changed = deepcopy(values)
        changed[0,0,0,0,0,1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            analysis.grade(changed, mass, BAND)

    def test_native_registry_and_all_six_sealed_tapes(self):
        _, _, _, generated = scalar_fixture()
        checkpoints = {str(seed): sha256(str(seed).encode()).hexdigest() for seed in analysis.SEEDS}
        registry = {"study": native.REGISTRY, "protocol_sha256": owner.PROTOCOL, "stage_sha256": owner.NATIVE_SHA,
                    "prior_grade_sha256": native.BASE_GRADE, "prior_jobs_sha256": native.BASE_REGISTRY, "jobs": []}
        physics = {"six_conditions": {}, "exact_attempt_diagnostics": {"0.05": {"passed_conditions": {}}}}
        previous = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (seed, route) in enumerate(custody.SLOTS):
                parsed = json.loads(generated[i])
                side = f"{seed}-{route}"
                old = {"job_id": str(500+i), "execution_sha256": sha256(f"safe{i}".encode()).hexdigest(),
                       "tape_sha256": sha256(f"tape{i}".encode()).hexdigest()}
                previous.append(old)
                job = {"seed": seed, "route": route, "job_id": str(600+i), "account": "joel.harley"}
                report = {**job, "study": native.WORKER, "phase": "removed_only_post_grade", "protocol_sha256": owner.PROTOCOL,
                          "stage_sha256": owner.NATIVE_SHA, "prior_grade_sha256": native.BASE_GRADE, "prior_jobs_sha256": native.BASE_REGISTRY,
                          "prior_raw_job_id": old["job_id"], "prior_worker_sha256": old["execution_sha256"], "prior_tape_sha256": old["tape_sha256"],
                          "materialization_sha256": native.MATERIAL, "source_release_sha256": native.RELEASE, "target_packet_sha256": native.TARGET,
                          "physics_receipt_sha256": custody.PHYSICS, "weight_tape_sha256": custody.WEIGHT_TAPE,
                          "archived_checkpoint_sha256": checkpoints[str(seed)], "stock_weight_sha256": parsed["stock_weight_sha256"],
                          "native_precision": custody.NATIVE_PRECISION, "model_receipt_sha256": native.MODEL,
                          "tokenizer_sha256": custody.TOKENIZER, "tokenizer_config_sha256": custody.TOKENIZER_CONFIG,
                          "articles": 24, "articles_by_width": dict.fromkeys(custody.BANDS, 12), "edits": list(native.EDITS),
                          "kl_parity_tolerance": native.TOLERANCE, "individual_records_exported": False, "native_vocabulary_words_serialized": False,
                          "owner_orientation_opened": False, "original_reserved_holdout_opened": False,
                          "physical_replay": parsed["physical_replay"], "technical": native.NATIVE_COUNTS | parsed["technical"]}
                physics["six_conditions"][side] = {"stock_weight_sha256": parsed["stock_weight_sha256"]}
                physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"][side] = {"by_signed_ray": parsed["physical_replay"]}
                result = root/f"reread-{side}-{job['job_id']}"
                digest = native.publish(result, report, parsed["records"])
                tape_digest = sha256((result/"kl-components.private.json").read_bytes()).hexdigest()
                registry["jobs"].append(job | {"execution_sha256": digest, "tape_sha256": tape_digest})
            six = native.index_registry(registry)
            safes, files = native.read_workers(root, six, previous, registry, {"old_checkpoints_sha256_by_seed": checkpoints}, physics)
            self.assertEqual([len(native.decoded_rows(safe, raw)) for safe, raw in zip(safes, files, strict=True)], [24]*6)
            wrong = deepcopy(registry)
            wrong["jobs"][-1]["job_id"] = wrong["jobs"][0]["job_id"]
            with self.assertRaisesRegex(ValueError, "duplicated or missing"):
                native.index_registry(wrong)
            with (result/"kl-components.private.json").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "bytes differ from the registered seal"):
                native.read_workers(root, six, previous, registry, {"old_checkpoints_sha256_by_seed": checkpoints}, physics)

    def test_shell_syntax(self):
        with Path(__file__).with_name("grade_gold_kl.sbatch").open("rb") as script:
            subprocess.run(["/bin/bash", "-n"], stdin=script, check=True)


if __name__ == "__main__":
    unittest.main()
