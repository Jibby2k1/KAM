"""Generated checks of role custody, two-width input admission, and checkpoint bytes."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import torch

from native_learning import BANDS, admit_materialization, read_private, rows_for_role, write_tensors


def source():
    rows = []
    for i in range(16):
        width = 4096 + i // 8
        prompts = {role: [128000] + [1] * (width - 2) + [j + 10]
                   for j, role in enumerate(("I", "S", "R"))}
        rows.append({"id": f"{i:064x}", "prompt_width": width, "width_band": BANDS[i // 8],
                     "views": prompts, "target": [450, 451, 452]})
    return {"study": "kam-nq-write-learning-token-wire-v1", "role": "basis", "rows": rows}


class Learning(TestCase):
    def test_exact_width_split_and_non_training_role_are_enforced(self):
        wire = source()
        self.assertEqual(len(rows_for_role(wire, "basis", 128000, 128256)), 16)
        wire["rows"][8]["width_band"] = BANDS[0]
        with self.assertRaisesRegex(ValueError, "context band"):
            rows_for_role(wire, "basis", 128000, 128256)
        wire = source()
        wire["role"] = "development"
        with self.assertRaisesRegex(ValueError, "invalid role"):
            rows_for_role(wire, "basis", 128000, 128256)

    def test_source_seal_is_bound_to_training_wire_and_lineage(self):
        values = {key: "c" * 64 for key in ("protocol_sha256", "source_seal_sha256", "source_roster_sha256",
                                           "source_registry_sha256", "intake_implementation_sha256",
                                           "registration_sha256")}
        receipt = {"study": "kam-nq-write-learning-role-materialization-v1", **values,
                   "artifact_sha256": {"basis/tokens.private.json": "b" * 64},
                   "model_run": False, "predecessor_source_or_membership_opened": False,
                   "development_targets_owner_only": True,
                   "fit_worker_can_read_development_labels_from_training_bundle": False,
                   "technical_violations": 0, "materialized_by_role": {"basis": {"cases": 16}}}
        admit_materialization(receipt, values, "basis", "b" * 64)
        modified = deepcopy(receipt)
        modified["artifact_sha256"]["basis/tokens.private.json"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "exact separately issued"):
            admit_materialization(modified, values, "basis", "b" * 64)
        modified = receipt | {"predecessor_source_or_membership_opened": True}
        with self.assertRaisesRegex(ValueError, "exact separately issued"):
            admit_materialization(modified, values, "basis", "b" * 64)

    def test_private_tensor_write_has_no_overwrite_and_matches_exact_words(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.private.pt"
            items = {0: torch.zeros(3), 4: torch.tensor([1., 2., 3.])}
            pin = write_tensors(path, items)
            payload = read_private(path, pin)
            self.assertEqual(sha256(payload).hexdigest(), pin)
            reloaded = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
            torch.testing.assert_close(reloaded[4], items[4], atol=0, rtol=0)
            with self.assertRaises(FileExistsError):
                write_tensors(path, {0: torch.ones(3)})
            self.assertEqual(read_private(path, pin), payload)
            with self.assertRaisesRegex(ValueError, "registered bytes"):
                read_private(path, "f" * 64)
            alias = path.with_name("alias")
            alias.symlink_to(path)
            with self.assertRaises(OSError):
                read_private(alias, pin)


if __name__ == "__main__":
    main()
