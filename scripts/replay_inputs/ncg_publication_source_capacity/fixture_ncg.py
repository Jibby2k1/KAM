"""Invented, network-free fixtures for NCG acquisition and source qualification."""

from copy import deepcopy
from email.message import Message
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError

import acquire_ncg as acq
import ncg_source_census as ncg
from build_metadata_lock import git_oid


class Response(io.BytesIO):
    status = 200

    def __init__(self, body, url, **headers):
        super().__init__(body)
        self.url = url
        self.headers = Message()
        for key, value in headers.items():
            self.headers[key.replace("_", "-")] = str(value)

    def geturl(self):
        return self.url


def source_fixture():
    body = b"Invented material only\n"
    leaf = acq.Leaf("generated/0/1234.56789-Stanza-out.txt", "native_stanza", len(body), git_oid("blob", body))
    return body, leaf, acq.Authority("1" * 64, "2" * 64, "3" * 64, "4" * 64, (leaf,), {})


def paper_fixture(index, role="batch size", scalar="16", *, character=False, prefix=""):
    native = f"{prefix}{role} is {scalar} ."
    subject = "Contribution"
    graph = {"has": {"Hyperparameters": {"reports": {role: {"is": scalar, "from sentence": native}}}}}
    flat = (f"({subject}||has||Hyperparameters)\n(Hyperparameters||reports||{role})\n({role}||is||{scalar})\n").encode()
    spans = [(native.index(role), native.index(role) + len(role), role),
             (native.index(" is ") + 1, native.index(" is ") + 3, "is"),
             (native.rfind(scalar), native.rfind(scalar) + len(scalar), scalar)]
    rows = []
    for start, stop, text in spans:
        if character:
            rows.append(f"2\t{start}\t{stop}\t{text}")
        else:
            first = len(native[:start].split()) + 1
            last = first + len(text.split()) - 1
            rows.append(f"2\t{first}\t{last}\t{text}")
    return {
        "native": f"Invented work label {index} .\n{native}\n".encode(),
        "sentences": b"2\n",
        "entities": ("\n".join(rows) + "\n").encode(),
        "units": {"hyperparameters": [json.dumps(graph).encode(), flat]},
    }


def work_fixture(index, *, title=None):
    alias = ["arxiv", f"2020.{index + 10000}"]
    return {"status": "resolved", "rights": "admitted", "aliases": [alias], "canonical": alias,
            "title": title or f"Invented publication {index}", "metadata_sha256": "1" * 64}


def history_fixture():
    return {role: {"status": "available", "source_pins": ["a" * 64], "rows": [],
                   "coverage": dict.fromkeys(ncg.TYPES, "available")} for role in ncg.MANDATORY | ncg.OPTIONAL}


class Acquisition(unittest.TestCase):
    def test_live_metadata_lock_without_source_bytes(self):
        here = Path(__file__).resolve().parent
        protocol = here / "PROSPECT.md"
        pin = sha256(protocol.read_bytes()).hexdigest()
        actual = acq.source_authority(here, protocol, pin, acq.LOCK_PIN)
        self.assertEqual(len(actual.leaves), 2811)
        self.assertEqual(sum(leaf.size for leaf in actual.leaves), 9_818_836)
        self.assertEqual(len(actual.papers), 237)
        self.assertFalse(any(".pdf" in leaf.path.casefold() or "grobid" in leaf.path.casefold()
                             for leaf in actual.leaves))
        with self.assertRaisesRegex(acq.SourceStop, "unexpected_train_lock_pin"):
            acq.source_authority(here, protocol, pin, "0" * 64)
        with self.assertRaisesRegex(acq.SourceStop, "unexpected_source_prospect_pin"):
            acq.source_authority(here, protocol, "0" * 64, acq.LOCK_PIN)

    def test_http_limits_origin_retry_encoding_and_hash(self):
        body, leaf, _ = source_fixture()
        calls = []

        def once(url):
            calls.append(url)
            if len(calls) == 1:
                raise HTTPError(url, 503, "", {}, io.BytesIO())
            return Response(body, url, Content_Length=len(body))

        self.assertEqual(acq.fetch_leaf(leaf, opener=once, pause=lambda _: None), body)
        self.assertEqual(calls, [acq.URL_BASE + leaf.path] * 2)
        for dummy, reason in ((lambda u: Response(body + b"!", u), "size_mismatch"),
                              (lambda u: Response(b"a" * len(body), u), "blob_mismatch"),
                              (lambda u: Response(body, "https://invalid.example/"), "response_mismatch"),
                              (lambda u: Response(body, u, Content_Encoding="gzip"), "content_encoding")):
            with self.subTest(reason=reason), self.assertRaisesRegex(acq.SourceStop, reason):
                acq.fetch_leaf(leaf, opener=dummy, pause=lambda _: None)

    def test_atomic_snapshot_verified_cache_symlink_and_incomplete(self):
        body, leaf, authority = source_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve() / "owner"
            pin = "5" * 64
            fresh = acq.acquire(root, authority, pin, fetch=lambda _: body)
            replay = acq.acquire(root, authority, pin, offline=True, fetch=lambda _: self.fail("unexpected fetch"))
            self.assertEqual(fresh, replay)
            self.assertEqual(acq.verified_snapshot(root, authority, pin, fresh["snapshot_sha256"]), {leaf.path: body})
            with self.assertRaisesRegex(acq.SourceStop, "snapshot_digest_mismatch"):
                acq.verified_snapshot(root, authority, pin, "8" * 64)
            empty = Path(temp).resolve() / "bad"
            with self.assertRaisesRegex(acq.SourceStop, "publisher_size_mismatch"):
                acq.acquire(empty, authority, pin, fetch=lambda _: b"bad")
            self.assertFalse((empty / acq.SNAPSHOT).exists())
            outside = root.parent / "outside"
            outside.write_bytes(body)
            target = root / leaf.path
            target.unlink()
            target.symlink_to(outside)
            with self.assertRaisesRegex(acq.SourceStop, "invalid_owner_custody"):
                acq.acquire(root, authority, pin, offline=True)


class Census(unittest.TestCase):
    def test_both_exact_offset_conventions_and_utf8(self):
        for character in (False, True):
            parts = paper_fixture(0, prefix="é  ", character=character)
            lines, marked, profile, phrases, count = ncg.paper_geometry(parts)
            self.assertEqual(count, 3)
            observed = "documented_character_zero_half_open" if character else "publisher_token_one_inclusive"
            self.assertEqual(profile, observed)
            role = ncg.paper("invented/0", parts, (lines, marked, phrases, count), ncg.Counter(), ncg.Counter())
            witness = role[0]
            self.assertEqual(witness.native_order, (0, 1, 2))
            native = parts["native"]
            self.assertEqual([native[a:b].decode() for a, b in witness.byte_spans], ["batch size", "is", "16"])
        result = ncg.census({"invented/0": parts}, syntax_only=True)
        self.assertEqual(result["syntax_pass_papers"], 1)
        self.assertFalse(result["advance"])
        self.assertNotIn("triad_capacity", result)

    def test_conflicting_payload_and_parser_drift_close(self):
        parts = paper_fixture(0)
        parts["units"]["experimental-setup"] = paper_fixture(0, scalar="32")["units"]["hyperparameters"]
        lines, marked, _, phrases, count = ncg.paper_geometry(parts)
        reasons = ncg.Counter()
        self.assertFalse(ncg.paper("invented/0", parts, (lines, marked, phrases, count), ncg.Counter(), reasons))
        self.assertEqual(reasons["conflicting_paper_role"], 1)
        bad = deepcopy(parts)
        bad["entities"] = b"2\t0\t98\tnone\n"
        result = ncg.census({"invented/0": bad}, syntax_only=True)
        self.assertEqual(result["paper_coordinate_exclusions_by_reason"], {"phrase_convention_unresolved": 1})
        self.assertFalse(result["source_capacity_reported"])
        self.assertEqual(ncg.quantity("dropout", "20 %")[0], ncg.quantity("dropout", "0.2")[0])
        self.assertIsNone(ncg.quantity("learning_rate", "2 %"))
        self.assertIsNone(ncg.quantity("batch_size", "16.0"))

    def test_pair_history_closure_gate_and_nonexport(self):
        parts = {}
        works = {}
        historic = history_fixture()
        for i in range(72):
            directory = f"invented/{i:03d}"
            role = "batch size" if i < 36 else "number of layers"
            parts[directory] = paper_fixture(i, role=role, scalar=str(2 + i % 3), character=bool(i % 2))
            works[directory] = work_fixture(i)
        baseline = ncg.census(parts, work_rows=works, histories=historic)
        self.assertTrue(baseline["advance"])
        self.assertEqual(baseline["triad_capacity"], 24)
        self.assertEqual(baseline["components_represented_at_capacity"], 72)
        self.assertEqual(baseline["passing_roles"], 2)
        self.assertEqual(baseline["observed_offset_profiles"], {
            "publisher_token_one_inclusive": 36, "documented_character_zero_half_open": 36,
        })
        self.assertNotIn("Invented work label", json.dumps(baseline))
        self.assertNotIn("invented/", json.dumps(baseline))

        works["invented/001"]["title"] = works["invented/000"]["title"]
        historic["qasper"]["rows"] = [{"stable_id": [works["invented/000"]["canonical"]],
                                      "title": [], "ordered_body": [], "passage24": []}]
        result = ncg.census(parts, work_rows=works, histories=historic)
        self.assertEqual(result["prior_direct_papers"], 1)
        self.assertEqual(result["prior_transitive_additional_papers"], 1)
        self.assertEqual(result["triad_capacity"], 23)
        self.assertFalse(result["advance"])
        historic["scifact"]["status"] = "partial"
        incomplete = ncg.census(parts, work_rows=works, histories=historic)
        self.assertEqual(incomplete["mandatory_history_unavailable"], ["scifact"])
        self.assertFalse(incomplete["advance"])

    def test_owner_authority_rows_fail_closed(self):
        authority = acq.Authority("1" * 64, "2" * 64, "3" * 64, "4" * 64, (),
                                  {"invented/0": ("2020.10000", "arxiv", "2020.10000")})
        receipt = {"study": acq.STUDY + "-work-identities-v1", "protocol_sha256": authority.protocol_sha256,
                   "lock_sha256": authority.lock_sha256, "sources": {"invented": "1" * 64},
                   "papers": {"invented/0": work_fixture(0)}}
        self.assertEqual(ncg.identities(receipt, authority), receipt["papers"])
        bad = deepcopy(receipt)
        bad["papers"]["invented/0"]["aliases"] = [["arxiv", "2020.10100"]]
        with self.assertRaisesRegex(acq.SourceStop, "unproved_work_crosswalk"):
            ncg.identities(bad, authority)
        records = {role: {"status": "missing", "source_pins": [], "rows": [],
                          "coverage": dict.fromkeys(ncg.TYPES, "missing")}
                   for role in ncg.MANDATORY | ncg.OPTIONAL}
        projection = {"study": acq.STUDY + "-history-projection-v1", "protocol_sha256": authority.protocol_sha256,
                      "snapshot_sha256": "8" * 64, "normalizer": ncg.NORMALIZER, "roles": records}
        self.assertEqual(ncg.history(projection, authority, "8" * 64), records)
        records["qasper"]["coverage"]["title"] = "available"
        with self.assertRaisesRegex(acq.SourceStop, "unavailable_history_cannot_claim_coverage"):
            ncg.history(projection, authority, "8" * 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
