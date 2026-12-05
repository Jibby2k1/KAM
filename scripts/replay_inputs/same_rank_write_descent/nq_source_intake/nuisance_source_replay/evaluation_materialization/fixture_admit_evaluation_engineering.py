"""Generated registry verifies that the score-free prerequisite is mandatory and exact."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import admit_evaluation_engineering as gate


class Prerequisite(unittest.TestCase):
    def test_exact_receipts_before_release(self):
        roster = [{"job_id": job} for job in gate.SUBMITTED]
        digest = gate.custody.file_digest
        good = {"engineering_materialization_sha256": gate.MATERIAL,
                "engineering_source_release_sha256": gate.RELEASE,
                "engineering_target_packet_sha256": gate.TARGETS,
                "jobs": roster}
        events = []

        def verify(registry, score, result_root):
            events.append(result_root)
            self.assertEqual(registry, good)
            self.assertEqual(score, gate.SCORE)
            return [f"{i:064x}" for i in range(6)]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            right = root / "right.safe.json"
            corrupted = root / "corrupted.safe.json"
            self.assertEqual(gate.custody.write_once(right, good), digest(good))
            bad = deepcopy(good)
            bad["jobs"].reverse()
            self.assertEqual(gate.custody.write_once(corrupted, bad), digest(bad))
            with self.assertRaisesRegex(ValueError, "exact complete earlier"):
                gate.admit(corrupted, digest(bad), root, verifier=verify)
            self.assertEqual(events, [])
            with self.assertRaises(ValueError):
                gate.admit(right, digest(bad), root, verifier=verify)
            self.assertEqual(events, [])
            self.assertEqual(gate.admit(right, digest(good), root, verifier=verify), good)
            self.assertEqual(events, [root])
            with self.assertRaisesRegex(ValueError, "six safe technical"):
                gate.admit(right, digest(good), root, verifier=lambda *_: ["a" * 64] * 6)


if __name__ == "__main__":
    os.umask(0o077)
    unittest.main()
