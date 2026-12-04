"""Invented prior-job output and digest-only owner custody checks."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_predecessor as predecessor


class Receipt(unittest.TestCase):
    def fixture(self, root):
        relative = root/"kam_nq_source_roster_prefix27_results_v1"
        role = relative/"roster-54250303"
        role.mkdir(mode=0o700,parents=True)
        authority = relative/"authority"
        authority.mkdir(mode=0o700)
        logs = root/"kam_nq_source_roster_prefix27_logs_v1"
        logs.mkdir(mode=0o700)

        def write(path,data):
            path.write_bytes(data)
            path.chmod(0o600)
            return sha256(data).hexdigest()

        key = b"x"*32
        private = role/"membership.private.json"
        membership_pin = write(private,b"arbitrary fictional owner-only words")
        write(authority/"roster-key.bin",key)
        safe = {"study":predecessor.STUDY,"role":predecessor.ROLE,"role_protocol_sha256":predecessor.PROTOCOL,
                "publisher_registry_sha256":predecessor.PUBLISHER,"prefix27_capacity_sha256":predecessor.CAPACITY,
                "prior_membership_seal_sha256":predecessor.SEAL,"history_ledger_sha256":predecessor.HISTORY,
                "source_capacity_by_width":{"2k-4k":67,"4k-8k":96},"sealed_by_width":{"2k-4k":48,"4k-8k":48},
                "membership_issued":True,"capacity_replayed_exactly":True,"previous_memberships_replayed_exactly":True,
                "complete_original_capacity_receipt_reproduced":True,"predecessor_reserved_components":112,
                "model_run":False,"answer_labels_issued":False,"scoring_authorized":False,
                "held_scores_opened":False,"worker_tokens_materialized":False,"membership_sha256":membership_pin,
                "membership_key_sha256":sha256(predecessor.KEY_DOMAIN+key).hexdigest()}
        safe_pin = write(role/"reservation.safe.json",json.dumps(safe).encode())
        log = logs/"roster-54250303.out"
        write(log,f"module startup\n{safe_pin} reservation.safe.json\n".encode())
        return safe_pin,membership_pin,private,log

    def test_authentication_never_parses_opaque_bytes(self):
        with TemporaryDirectory() as work, patch.object(predecessor,"job_completed") as jobs:
            root = Path(work)
            safe,pin,private,_ = self.fixture(root)
            self.assertEqual(predecessor.verify(root,"fixture"),(safe,pin))
            self.assertEqual(jobs.call_count,2)
            private.write_bytes(b"altered owner-only fixture")
            with self.assertRaisesRegex(ValueError,"protected pointer file differs"):
                predecessor.verify(root,"fixture")

    def test_wrong_job_status_and_duplicate_seal_stop(self):
        with patch.object(predecessor,"check_output",return_value="54250303|RUNNING|0:0|fixture|uf-dsi|hpg-default|cpu=1\n"):
            with self.assertRaisesRegex(ValueError,"successful exact owner CPU"):
                predecessor.job_completed("54250303","fixture")
        with TemporaryDirectory() as work, patch.object(predecessor,"job_completed"):
            root = Path(work)
            safe,_,_,log = self.fixture(root)
            with log.open("ab") as out:
                out.write(f"{safe} reservation.safe.json\n".encode())
            with self.assertRaisesRegex(ValueError,"output commitment"):
                predecessor.verify(root,"fixture")


if __name__ == "__main__":
    unittest.main()
