"""Owner-wrapper integration using exact-size invented archives only."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import grade_coordinate_procrustes as grade
from owner_profiles import FrozenProfiles
from stage_contract import STAGE_FILES, verify_stage


def create_stage(stage):
    authority = stage / "authority"
    authority.mkdir(mode=0o700)
    paths = []
    for index, name in enumerate(STAGE_FILES):
        path = stage / name
        if name == "owner_profiles.py":
            import owner_profiles
            source = Path(owner_profiles.__file__).read_bytes()
        elif name == "PROTOCOL.md":
            from owner_profiles import __file__ as owner_code
            source = (Path(owner_code).parent.parent / "profile_coordinate_alignment" / "PROSPECT.md").read_bytes()
        else:
            source = f"invented stage member {index}\n".encode()
        path.write_bytes(source)
        path.chmod(0o600)
        paths.append((sha256(source).hexdigest(), name))
    data = "".join(f"{digest}  {name}\n" for digest, name in sorted(paths, key=lambda pair: pair[1])).encode()
    seal = stage / "SOURCE.sha256"
    seal.write_bytes(data)
    seal.chmod(0o600)
    return sha256(data).hexdigest(), dict((name, digest) for digest, name in paths)["PROTOCOL.md"]


def invented_profiles():
    rng = np.random.default_rng(230)
    panels = {}
    for name, n in grade.FAMILIES.items():
        profiles = np.empty((3, 2, 4, n, 32), dtype=np.float64)
        scales = np.ones((3, 2, 3, 2))
        strata = np.tile((0, 1), n // 2) if name == "hotpot" else np.ones(n, dtype=np.uint8)
        q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
        for fit in range(3):
            for arm in range(2):
                profiles[fit, arm, 0] = .5 + rng.normal(0, .025, (n, 32))
                for age in range(1, 4):
                    prior = profiles[fit, arm, age - 1] - .5
                    rotation = q if arm == 0 else q.T
                    profiles[fit, arm, age] = .5 + prior @ rotation
        folds = (np.arange(n // 2), np.arange(n // 2, n))
        same_shape = np.zeros_like(scales)
        other_shape = np.zeros((3, 2, 3))
        panels[name] = FrozenProfiles(grade.ARCHIVE_SCOPES[name], profiles, strata, folds, scales,
                                      same_shape, other_shape, other_shape, same_shape, grade.SEEDS,
                                      grade.alignment.GEOMETRY_ARMS, grade.AGES, "a" * 64, "b" * 64)
    return panels


class Integration(unittest.TestCase):
    def test_sealed_stage_and_real_size_invented_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            pin, protocol = create_stage(stage)
            self.assertEqual(len(verify_stage(stage, pin, protocol)), len(STAGE_FILES))
            for wrong in ((pin, "c" * 64), ("a" * 64, protocol)):
                with self.assertRaises(ValueError):
                    verify_stage(stage, *wrong)
            member = stage / "authority" / "metric_strain.py"
            original = member.read_bytes()
            member.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_stage(stage, pin, protocol)
            member.write_bytes(original)
            member.chmod(0o644)
            with self.assertRaises(ValueError):
                verify_stage(stage, pin, protocol)
            member.chmod(0o600)

            release = stage / "release-42"
            release.mkdir(mode=0o700)
            path = release / "held-coordinate-procrustes.safe.json"
            hot, wiki = stage / "invented_hotpot", stage / "invented_2wiki"
            panels = invented_profiles()
            with patch.object(grade, "load_frozen_profiles", return_value=panels) as load:
                start = time.perf_counter()
                digest = grade.grade(stage, pin, protocol, hot, wiki, path)
                elapsed = time.perf_counter() - start
                load.assert_called_once_with(hot, wiki, stage / "authority")
                with self.assertRaisesRegex(ValueError, "fresh safe aggregate"):
                    grade.grade(stage, pin, protocol, hot, wiki, path)
            actual = path.read_bytes()
            self.assertEqual(sha256(actual).hexdigest(), digest)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            receipt = json.loads(actual)
            self.assertEqual(receipt["comparisons_reported"], 72)
            self.assertFalse(receipt["individual_profiles_or_rotations_exported"])
            self.assertFalse(receipt["model_outputs_or_labels_opened"])
            self.assertFalse(receipt["gpu_requested"])
            for name in grade.FAMILIES:
                report = receipt["sources"][name]
                self.assertEqual(len(report["cells"]), 36)
                self.assertTrue(report["late_screen"]["all_fixed_cells_pass"])
                self.assertTrue(all(cell["correspondence_reference"]["valid_draws"] == 256
                                    for cell in report["cells"]))
            for field in (b'"profiles":', b'"matrix":', b'"logits":', b'"request_id":', b'"rotations":'):
                self.assertNotIn(field, actual)
            print(f"generated two-archive CPU grade: {elapsed:.2f}s ({len(actual)} aggregate bytes)")

    def test_manifest_path_swaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            pin, protocol = create_stage(stage)
            protocol_file = stage / "PROTOCOL.md"
            raw = protocol_file.read_bytes()
            protocol_file.unlink()
            outsider = stage / "lookalike"
            outsider.write_bytes(raw)
            outsider.chmod(0o600)
            protocol_file.symlink_to(outsider)
            with self.assertRaises(OSError):
                verify_stage(stage, pin, protocol)
            protocol_file.unlink()
            protocol_file.write_bytes(raw)
            protocol_file.chmod(0o600)
            manifest = stage / "SOURCE.sha256"
            forged = manifest.read_bytes()
            forged = forged.replace(b"  PROTOCOL.md\n", b"  ../PROTOCOL.md\n")
            manifest.write_bytes(forged)
            with self.assertRaisesRegex(ValueError, "unexpected or duplicate"):
                verify_stage(stage, sha256(forged).hexdigest(), protocol)


if __name__ == "__main__":
    old = os.umask(0o077)
    try:
        unittest.main()
    finally:
        os.umask(old)
