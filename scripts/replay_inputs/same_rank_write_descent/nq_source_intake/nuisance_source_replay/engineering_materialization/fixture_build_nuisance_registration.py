"""Invented exact source receipt and selected-role SHA-only registration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_nuisance_registration as register
from fixture_materialize_nuisance_role import fixture


class Registration(unittest.TestCase):
    def test_only_selected_pointer_and_known_complete_source(self):
        _,safe,pointers,_=fixture()
        pin=register.n.digest(safe)
        with TemporaryDirectory() as directory, patch.object(register.n.intake,"CURRENT_SOURCE_ROSTER",safe["prefix45_source_roster_sha256"]):
            base=Path(directory)
            root=base/register.ROLE_ROOT
            stage=root/"source"
            stage.mkdir(mode=0o700,parents=True)
            result=root/"results"/f"replay-{register.JOB}"
            result.mkdir(mode=0o700,parents=True)
            logs=root/"logs"
            logs.mkdir(mode=0o700)
            register.n.census.write_private(result/"fresh-source.safe.json",safe)
            role_file=result/"engineering.private.json"
            register.n.census.write_private(role_file,pointers["engineering"])
            (logs/f"{register.JOB}.out").write_bytes(f"{pin} fresh-source.safe.json\n".encode())
            accounting=f"{register.JOB}|COMPLETED|0:0|{base.name}|uf-dsi|hpg-default|{stage}|cpu=1\n"
            with patch.object(register,"check_output",return_value=accounting):
                value=register.prepare(base,role="engineering",expected_source=pin,protocol_sha="c"*64)
                self.assertEqual(value,register.n.registration_for(safe,"engineering",protocol_sha256="c"*64,safe_sha256=pin))
                self.assertFalse(value["worker_targets_authorized"])
                with self.assertRaises(FileNotFoundError):
                    register.prepare(base,role="evaluation",expected_source=pin,protocol_sha="c"*64)
                with self.assertRaisesRegex(ValueError,"authenticated stdout"):
                    register.prepare(base,role="engineering",expected_source="e"*64,protocol_sha="c"*64)
                with role_file.open("ab") as file:
                    file.write(b"changed")
                with self.assertRaisesRegex(ValueError,"protected pointer bytes changed"):
                    register.prepare(base,role="engineering",expected_source=pin,protocol_sha="c"*64)
            with patch.object(register,"check_output",return_value=accounting.replace("COMPLETED","RUNNING")):
                with self.assertRaisesRegex(ValueError,"completed approved source"):
                    register.prepare(base,role="engineering",expected_source=pin,protocol_sha="c"*64)


if __name__=="__main__":
    unittest.main()
