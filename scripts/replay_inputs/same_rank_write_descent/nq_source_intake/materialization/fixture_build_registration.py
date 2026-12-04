"""Generated completed-source and no-issue registration tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_registration as register
from fixture_learning_roles import generated_seal


class Registration(unittest.TestCase):
    def test_exact_gate_binding_and_stale_commitment(self):
        _,safe,_,pointers,_ = generated_seal()
        safe.update(prefix27_reservation_sha256=register.PREDECESSOR_SAFE,
                    prefix27_membership_sha256=register.PREDECESSOR_PRIVATE)
        for role,tape in pointers.items():
            tape.update(prefix27_reservation_sha256=register.PREDECESSOR_SAFE,
                        prefix27_membership_sha256=register.PREDECESSOR_PRIVATE)
            safe["membership_sha256_by_role"][role] = register.digest(tape)
        safe_pin = register.digest(safe)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            results = root/"results"/f"intake-{register.SOURCE_JOB}"
            results.mkdir(mode=0o700,parents=True)
            logs = root/"logs"
            logs.mkdir(mode=0o700)
            summary = results/"source-intake.safe.json"
            register.issue.census.write_private(summary,safe)
            for role,value in pointers.items():
                register.issue.census.write_private(results/f"{role}.private.json",value)
            log = logs/f"{register.SOURCE_JOB}.out"
            log.write_text(f"{safe_pin} source-intake.safe.json\n")
            completed = f"{register.SOURCE_JOB}|COMPLETED|0:0|fixture|uf-dsi|hpg-default|cpu=1\n"
            with patch.object(register,"check_output",return_value=completed):
                observed = register.authenticate_source(root,"fixture",safe_pin)
                self.assertEqual(observed,register.registration_value(safe,safe_pin))
                register.issue.admit_registration(observed,safe,protocol_sha256=register.PROTOCOL_PIN,
                                                  source_seal_sha256=safe_pin)
                with self.assertRaisesRegex(ValueError,"completed CPU job release"):
                    register.authenticate_source(root,"fixture","a"*64)
                with (results/"development.private.json").open("ab") as stream:
                    stream.write(b"unexpected")
                with self.assertRaisesRegex(ValueError,"protected learning pointer"):
                    register.authenticate_source(root,"fixture",safe_pin)
            with patch.object(register,"check_output",return_value=completed.replace("COMPLETED","RUNNING")):
                with self.assertRaisesRegex(ValueError,"allocation is not complete"):
                    register.authenticate_source(root,"fixture",safe_pin)

    def test_source_with_no_seal_has_no_registration(self):
        _,safe,*_ = generated_seal()
        safe.update(prefix27_reservation_sha256=register.PREDECESSOR_SAFE,
                    prefix27_membership_sha256=register.PREDECESSOR_PRIVATE,
                    source_capacity_passed=False,membership_issued=False,membership_sha256_by_role={})
        with self.assertRaisesRegex(ValueError,"did not release"):
            register.registration_value(safe,register.digest(safe))


if __name__ == "__main__":
    unittest.main()
