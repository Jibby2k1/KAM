"""Check the exact public member roster and generated custody failures."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import acquire_members as intake


class Intake(TestCase):
    def test_authority_and_fixed_bounds(self):
        authority = Path(__file__).resolve().parents[2] / "nq_publisher_train_source/hf/hf-default-train.authority.v2.json"
        ranked = intake.member_registry(authority)
        self.assertEqual(len(ranked), 45)
        self.assertEqual(ranked[27]["path"], "default/train-00237-of-00287.parquet")
        self.assertEqual(ranked[-1]["path"], "default/train-00159-of-00287.parquet")
        self.assertEqual(sum(row["bytes"] for row in ranked[27:]), intake.NEW_BYTES)

    def test_download_content_and_unsafe_cached_member(self):
        payload = b"generated publisher member"
        metadata = {"path": "default/train-00000-of-00287.parquet", "bytes": len(payload),
                    "sha256": sha256(payload).hexdigest()}

        def invented_curl(options, check):
            self.assertTrue(check)
            self.assertIn("=https", options)
            self.assertEqual(options[-1], intake.BASE + "/" + metadata["path"] + "?download=true")
            Path(options[options.index("--output") + 1]).write_bytes(payload)

        with TemporaryDirectory() as folder, patch.object(intake.subprocess, "run", side_effect=invented_curl) as curl:
            root = Path(folder)
            intake.private_directory(root)
            intake.acquire_member(root, metadata)
            intake.acquire_member(root, metadata)
            self.assertEqual(curl.call_count, 1)
            file = root / Path(metadata["path"]).name
            self.assertEqual(file.read_bytes(), payload)
            file.write_bytes(bytes(len(payload)))
            with self.assertRaisesRegex(ValueError, "failed owner custody"):
                intake.acquire_member(root, metadata)
            file.unlink()
            os.symlink(root, file)
            with self.assertRaises(OSError):
                intake.acquire_member(root, metadata)


if __name__ == "__main__":
    main()
