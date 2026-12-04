"""Generated-only native-shape custody tests, with the archived word hash when supplied."""

import argparse
import ast
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import value_direction_exact_tape as tape


def identical_word_commitment(value):
    if isinstance(value, dict):
        return {str(key): identical_word_commitment(child) for key, child in value.items()}
    tape.check(value.device.type == "cpu" and value.dtype.is_floating_point, "invented source words")
    return sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def original_hash(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "word_commitment"]
    if len(nodes) != 1:
        raise ValueError("expected exactly one archived word commitment")
    namespace = {"sha256": sha256, "require": tape.check, "experiment": SimpleNamespace(torch=torch)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["word_commitment"]


def generated(function):
    geometry, records, physical_sizes = [], [], {}
    for ordinal in range(tape.ARTICLES):
        article = sha256(f"invented:{ordinal}".encode()).hexdigest()
        sizes = {"W": 1, "C": 2 if ordinal == 0 else 1}
        physical_sizes[article] = sizes

        def words(bank, code, dtype):
            value = torch.full((sizes[bank], tape.HIDDEN), float(code), dtype=dtype)
            value[0, 0] = 0.
            return value

        gradients = {host: {bank: words(bank, ordinal+1+2*host_idx+bank_idx, torch.float32)
                            for bank_idx, bank in enumerate(tape.BANKS)} for host_idx, host in enumerate(tape.HOSTS)}
        endpoints = {bank: {arm: {host: {sign: words(bank, 5+ordinal+arm_idx+host_idx+sig_idx, torch.bfloat16)
                                        for sig_idx, sign in enumerate(tape.SIGNS)}
                                 for host_idx, host in enumerate(tape.HOSTS)} for arm_idx, arm in enumerate(tape.ARMS)}
                     for bank in tape.BANKS}
        records.append({"id": article, "gradients": gradients, "endpoints": endpoints})
        geometry.append({"id": article, "passed": True, "reason_codes": [], "width": 4096 if ordinal < 8 else 6144,
                         "gradient_words": function(gradients), "endpoint_words": function(endpoints)})
    basis = torch.zeros((tape.HIDDEN, tape.SPAN_RANK), dtype=torch.float64)
    basis[:tape.SPAN_RANK] = torch.eye(tape.SPAN_RANK, dtype=torch.float64)
    return geometry, records, physical_sizes, basis


class CustodyTests(unittest.TestCase):
    word_commitment = staticmethod(identical_word_commitment)

    def setUp(self):
        torch.set_num_threads(1)
        self.geometry, self.records, self.bank_sizes, self.basis = generated(self.word_commitment)
        self.args = {"seed": 731201, "job_id": "42", "geometry_tape_sha256": "2"*64,
                     "fit_authority_sha256": "3"*64, "geometry_rows": self.geometry, "bank_rows": self.bank_sizes,
                     "word_commitment": self.word_commitment}

    def save(self, path):
        out = tape.write_tape(path, **self.args, basis=self.basis, records=self.records)
        self.read_args = {**self.args, "expected_sha256": out["tensor_tape_sha256"],
                          "expected_bytes": out["tensor_tape_bytes"],
                          "expected_basis_sha256": out["basis_words_sha256"]}
        return out

    def test_roundtrip_word_hashes_cpu_and_no_overwrite(self):
        with TemporaryDirectory() as fixture:
            path = Path(fixture)/"geometry-tensors.private.pt"
            result = self.save(path)
            self.assertEqual(result["tensors"], 961)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with patch.object(torch, "load", wraps=torch.load) as load:
                basis, rows = tape.load_tape(path, **self.read_args)
                self.assertEqual(load.call_args.kwargs, {"map_location": "cpu", "weights_only": True})
            self.assertEqual(self.word_commitment(basis), result["basis_words_sha256"])
            self.assertEqual(tuple(rows), tuple(row["id"] for row in self.records))
            for row in self.geometry:
                self.assertEqual(self.word_commitment(rows[row["id"]]["gradients"]), row["gradient_words"])
                self.assertEqual(self.word_commitment(rows[row["id"]]["endpoints"]), row["endpoint_words"])
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.save(path)

    def test_reject_symlink_mode_hash_fit_and_basis(self):
        with TemporaryDirectory() as fixture:
            path = Path(fixture)/"geometry-tensors.private.pt"
            self.save(path)
            alias = path.with_name("alias.private.pt")
            alias.symlink_to(path)
            with self.assertRaises(OSError):
                tape.load_tape(alias, **self.read_args)
            seal_args = {key: self.read_args[key] for key in ("expected_sha256", "expected_bytes")}
            with patch.object(torch, "load", side_effect=AssertionError("CPU seal deserialized tensors")):
                self.assertTrue(tape.verify_file(path, **seal_args))
                alias.unlink()
                os.link(path, alias)
                with self.assertRaisesRegex(ValueError, "link"):
                    tape.verify_file(path, **seal_args)
                alias.unlink()
            path.chmod(0o640)
            with self.assertRaisesRegex(ValueError, "mode"):
                tape.load_tape(path, **self.read_args)
            path.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "fit or phase lineage"):
                tape.load_tape(path, **(self.read_args | {"seed": 731221}))
            with self.assertRaisesRegex(ValueError, "basis words"):
                tape.load_tape(path, **(self.read_args | {"expected_basis_sha256": "4"*64}))
            with path.open("r+b") as handle:
                handle.seek(300)
                word = handle.read(1)
                handle.seek(300)
                handle.write(bytes([word[0] ^ 1]))
            with patch.object(torch, "load", side_effect=AssertionError("unauthenticated file parsed")), \
                 self.assertRaisesRegex(ValueError, "bytes changed"):
                tape.load_tape(path, **self.read_args)

    def test_mismatch_is_aggregate_and_signed_zero_is_a_word_change(self):
        self.records[0]["gradients"]["removed"]["W"][0, 0] = -0.
        self.records[1]["endpoints"]["W"]["oracle_span"]["sham"]["plus"][0, 0] = -0.
        result = tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)
        self.assertEqual({key: result[key] for key in ("gradient_word_mismatches", "endpoint_word_mismatches",
                                                        "articles_with_word_mismatch")},
                         {"gradient_word_mismatches": 1, "endpoint_word_mismatches": 1,
                          "articles_with_word_mismatch": 2})
        with TemporaryDirectory() as fixture:
            path = Path(fixture)/"geometry-tensors.private.pt"
            with self.assertRaises(tape.WordMismatch) as stop:
                self.save(path)
            self.assertEqual(stop.exception.diagnostics, result)
            self.assertNotIn(self.records[0]["id"], str(stop.exception))
            self.assertFalse(path.exists())

    def test_explicit_shape_dtype_finiteness_and_geometry_failures(self):
        first = self.records[0]
        bad = first["gradients"]["removed"]["C"]
        first["gradients"]["removed"]["C"] = bad.reshape(-1, 1)
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)
        first["gradients"]["removed"]["C"] = bad.bfloat16()
        with self.assertRaisesRegex(ValueError, "wrong shape, dtype"):
            tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)
        first["gradients"]["removed"]["C"] = bad
        bad[0, 0] = torch.inf
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)
        bad[0, 0] = 0.
        self.records[0], self.records[1] = self.records[1], self.records[0]
        with self.assertRaisesRegex(ValueError, "article order"):
            tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)
        self.geometry[0]["passed"] = False
        with self.assertRaisesRegex(ValueError, "failed, ambiguous"):
            tape.audit_records(self.records, self.geometry, self.bank_sizes, self.word_commitment)

    def test_basis_is_exact_and_orthonormal(self):
        self.basis[0, 0] = 2.
        with TemporaryDirectory() as fixture:
            path = Path(fixture)/"geometry-tensors.private.pt"
            with self.assertRaisesRegex(ValueError, "orthonormal"):
                self.save(path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ancestor", type=Path)
    args, rest = cli.parse_known_args()
    if args.ancestor:
        CustodyTests.word_commitment = staticmethod(original_hash(args.ancestor))
    unittest.main(argv=[os.path.basename(__file__), *rest])
