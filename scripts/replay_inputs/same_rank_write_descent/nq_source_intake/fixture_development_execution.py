"""Verify only the declared native jobs and ordered development views are released."""

from copy import deepcopy
from pathlib import Path
from unittest import TestCase, main

from development_grade import reduce_tapes
from development_score import assemble_role
from development_seal import completed_jobs, slot_paths
from grade_development import AGES, BASES, BANDS, FITS, ROUTES


def invented_role():
    lineage = dict.fromkeys(("protocol_sha256", "registration_sha256", "source_seal_sha256",
                             "source_roster_sha256", "source_registry_sha256", "intake_implementation_sha256",
                             "membership_sha256"), "a" * 64)
    wire = {"study": "kam-nq-write-learning-token-wire-v1", "role": "development", **lineage, "rows": []}
    orientation = {"study": "kam-nq-write-learning-development-orientation-v1", "role": "development",
                   "wire_sha256": "b" * 64, **lineage, "rows": []}
    for index in range(16):
        width = 4096 + index // 8
        base = {"id": f"{index:064x}", "prompt_width": width, "width_band": BANDS[index // 8]}
        wire["rows"].append({**base, "views": [[128000] + [1] * (width - 2) + [letter]
                                                for letter in (25, 24, 26)]})
        orientation["rows"].append({**base, "view_roles": ["R", "I", "S"], "target": [5, 6]})
    return wire, orientation


class Execution(TestCase):
    def test_accounting_rejects_missing_failed_and_bala_native_workers(self):
        ok = "120|COMPLETED|0:0|joel.harley|hpg-rtx6000|cpu=4,gres/gpu=1"
        self.assertEqual(completed_jobs(ok + "\n", {"120"}), {"120": "joel.harley"})
        for value, jobs, message in (
            (ok.replace("joel.harley", "bala1s"), {"120"}, "complete non-Bala"),
            (ok.replace("0:0", "1:0"), {"120"}, "complete non-Bala"),
            (ok, {"120", "121"}, "did not confirm all"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                completed_jobs(value, jobs)

    def test_registry_requires_separate_jobs_in_all_30_slots(self):
        groups = [f"{seed}-{route}" for seed in FITS for route in ROUTES]
        pairs = {key: {"job_id": str(i+100), "execution_sha256": "a" * 64} for i, key in enumerate(groups)}
        paths = [f"{key}-{basis}" for key in groups for basis in BASES]
        fits = {key: {"job_id": str(i+200), "execution_sha256": "a" * 64} for i, key in enumerate(paths)}
        self.assertEqual(len(slot_paths(Path("/protected"), pairs, fits)[1]), 30)
        fits[paths[0]]["job_id"] = pairs[groups[0]]["job_id"]
        with self.assertRaisesRegex(ValueError, "own independently confirmed"):
            slot_paths(Path("/protected"), pairs, fits)

    def test_role_preserves_registered_view_orientation_and_omits_other_roles(self):
        wire, labels = invented_role()
        row = assemble_role(wire, labels, "b" * 64, 128256, 128000)[0]
        self.assertEqual({name: row["views"][name][-1] for name in ("I", "S", "R")},
                         {"I": 24, "S": 26, "R": 25})
        labels["rows"][-1]["id"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "common order"):
            assemble_role(wire, labels, "b" * 64, 128256, 128000)

    def test_grade_requires_identical_untouched_reader_all_routes(self):
        rows = [{"id": f"{i:064x}", "width_band": BANDS[i // 8], "untouched": [1., 1., 2.],
                 "fitted": {basis: [[1.1, 1.1, 2.] for _ in AGES] for basis in BASES}} for i in range(16)]
        by_case = {f"{seed}-{route}": deepcopy(rows) for seed in FITS for route in ROUTES}
        score = reduce_tapes(by_case)
        self.assertEqual(score["untouched_nll_by_view"], [1., 1., 2.])
        by_case[f"{FITS[1]}-{ROUTES[1]}"][0]["untouched"][0] += .01
        with self.assertRaisesRegex(ValueError, "untouched reader"):
            reduce_tapes(by_case)


if __name__ == "__main__":
    main()
