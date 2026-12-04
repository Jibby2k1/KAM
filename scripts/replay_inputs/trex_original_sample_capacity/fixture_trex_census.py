"""Invented-data checks for ZIP admission, strict parsing and source geometry."""

from functools import lru_cache
from hashlib import md5, sha256
from itertools import combinations, product
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import run_trex_census as driver
import trex_census as core


def term(uid, surface, low):
    route = "prop/direct/" if uid.startswith("P") else "entity/"
    return {"uri": "http://www.wikidata.org/" + route + uid, "surfaceform": surface,
            "boundaries": [low, low + len(surface)]}


def invented(identifier, triples):
    text, limits, rows = "", [], []
    for ordinal, (subject, predicate, payload, label) in enumerate(triples):
        noun, verb = f"Subject{subject}", f"Relation{predicate}"
        start = len(text)
        text += f"{noun} {verb} {label}."
        limits.append([start, len(text)])
        rows.append({"sentence_id": ordinal, "subject": term(subject, noun, start),
                     "predicate": term(predicate, verb, start + len(noun) + 1),
                     "object": term(payload, label, start + len(noun) + len(verb) + 2),
                     "annotator": "SPOAligner"})
        text += "\n"
    uri = "http://www.wikidata.org/entity/" + identifier
    return {"docid": uri, "uri": uri, "title": f"Title {identifier}", "text": text,
            "sentences_boundaries": limits, "triples": rows}


def candidate(number, predicate="P36", *, value=None, label=None, typed=True):
    subject, value = f"Q{100 + number}", value or f"Q{200 + number}"
    label = label or f"Payload{value}"
    triples = [(subject, predicate, value, label)]
    if typed:
        triples += [(subject, "P31", "Q501", "Subject type"), (value, "P31", "Q502", "Payload type")]
    return invented(f"Q{number}", triples)


def history(title):
    namespaces = {kind: {"status": "unavailable", "keys": []} for kind in core.NAMESPACES}
    namespaces["article_title"] = {"status": "partial", "keys": [core.identity_key("article_title", title)]}
    return {"study": core.HISTORY_STUDY, "role": "nq", "normalizer": core.NORMALIZER,
            "authority_sha256": ["a" * 64], "namespaces": namespaces}


def qualification(rows, projections=None):
    return core.census(iter(rows), projections or {}, document_count=len(rows), triad_min=2, predicate_min=2, per_predicate=1)


def archive_fixture(rows, *, name="re-nlg_0-10000.json", trailing=b""):
    stream = io.BytesIO()
    if isinstance(rows, bytes):
        payload = rows
    else:
        payload = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    with ZipFile(stream, mode="w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(name, payload + trailing)
        info, = archive.infolist()
    raw = stream.getvalue()
    directory = driver.EOCD.unpack(raw[-22:])
    length, start = directory[5:7]
    archive_md5 = md5(raw, usedforsecurity=False).hexdigest()
    return raw, {"archive_name": "T-REx_json_sample.zip", "archive_bytes": len(raw), "publisher_supplied_md5": archive_md5,
                 "publisher_computed_md5": archive_md5, "owner_acquired_archive_sha256": None,
                 "central_directory_bytes": length, "central_directory_sha256": sha256(raw[start:start+length]).hexdigest(),
                 "members": [{"name": name, "method": ZIP_DEFLATED, "compressed_bytes": info.compress_size,
                              "uncompressed_bytes": info.file_size, "crc32": f"{info.CRC:08x}",
                              "expected_document_envelopes": len(rows)}]}


@lru_cache(None)
def brute_capacity(counts):
    options = []
    for triple in combinations(range(len(counts)), 3):
        if all(counts[index] for index in triple):
            options.append(1 + brute_capacity(tuple(count - (index in triple) for index, count in enumerate(counts))))
    return max(options, default=0)


class TestCensus(unittest.TestCase):
    def test_capacity_and_per_role_missingness(self):
        rows = [candidate(i, "P36" if i <= 3 else "P19") for i in range(1, 7)]
        result = qualification(rows)
        self.assertTrue(result["structural_capacity_gate_passed"])
        self.assertEqual(result["structural_triads_by_predicate"], {"P36": 1, "P19": 1})
        self.assertEqual(result["candidate_components"], 6)
        self.assertEqual(result["raw_triples"], 18)
        self.assertFalse(result["all_named_identity_projections_marked_complete"])
        self.assertFalse(result["confirmation_role_exists"])
        self.assertEqual(result, qualification(list(reversed(rows))))
        encoded = json.dumps(result)
        self.assertNotIn("Title", encoded)
        self.assertNotIn("Payload", encoded)

    def test_capacity_formula_exhaustive(self):
        for counts in product(range(4), repeat=4):
            self.assertEqual(core._capacity(counts), brute_capacity(counts), counts)
        self.assertEqual(core._capacity((6, 1, 1)), 1)

    def test_conflicting_objects_and_spans_and_missing_type(self):
        rows = [candidate(i) for i in range(1, 4)]
        ambiguous = invented("Q4", [("Q101", "P36", "Q999", "Alternate")])
        ambiguous["triples"][0]["object"]["boundaries"][1] -= 1
        rows += [ambiguous, candidate(5, typed=False)]
        result = qualification(rows)
        count = result["overlapping_exclusion_counts"]
        self.assertEqual(result["candidate_components"], 2)
        self.assertEqual(count["conflicting_or_unresolved_observed_objects"], 2)
        self.assertEqual(count["missing_or_bad_exact_mention"], 1)
        self.assertGreaterEqual(count["missing_or_conflicting_explicit_type"], 1)

    def test_history_alias_bridge_through_ineligible_article(self):
        primary = candidate(1)
        old = invented("Q9", [("Q101", "P36", "Q201", "PayloadQ201")])
        old["triples"][0]["annotator"] = "NoSubject-Triple-aligner"
        projections = {"nq": core.load_projection("nq", history(old["title"]), "b" * 64)}
        result = qualification([primary, old, candidate(2), candidate(3)], projections)
        self.assertEqual(result["direct_history_documents"], 1)
        self.assertEqual(result["excluded_history_documents"], 2)
        self.assertEqual(result["excluded_history_components"], 1)
        self.assertEqual(result["candidate_components"], 2)
        self.assertEqual(result["named_history_coverage"]["nq"]["namespaces"]["article_title"]["status"], "partial")

    def test_legacy_hits_withhold_whole_native_component(self):
        primary = candidate(1)
        old = invented("Q9", [("Q101", "P36", "Q201", "PayloadQ201")])
        old["triples"][0]["annotator"] = "NoSubject-Triple-aligner"
        bridge = SimpleNamespace(
            match=lambda title, _body, evidence: {("nq", "article_title")} if title == old["title"] and evidence else set(),
            coverage=lambda: {"opaque_fixture_coverage": True},
        )
        result = core.census([primary, old, candidate(2), candidate(3)], {}, legacy_bridge=bridge, document_count=4)
        self.assertEqual(result["excluded_history_documents"], 2)
        self.assertEqual(result["direct_history_by_role_and_namespace"]["nq"]["article_title"], 1)
        self.assertEqual(result["legacy_history_coverage"], {"opaque_fixture_coverage": True})

    def test_payload_collision_does_not_make_a_fake_triad(self):
        result = qualification([candidate(1, label="Same answer"), candidate(2, label="SAME ANSWER"), candidate(3)])
        self.assertEqual(result["components_excluded_by_display_collision"], 2)
        self.assertEqual(result["structural_triads_total"], 0)

    def test_archive_and_zlib_bounds(self):
        rows = [candidate(1)]
        rows[0]["text"] += "Ä" * 150000
        raw, registered = archive_fixture(rows)
        seal, offset = driver._authenticate(io.BytesIO(raw), registered)
        self.assertFalse(seal["member_payload_decoded"])
        member, = registered["members"]
        decoded = list(driver.documents(driver.expanded_chunks(io.BytesIO(raw), offset, member)))
        self.assertEqual(decoded, rows)
        stale = bytearray(raw)
        stale[offset] ^= 1
        with self.assertRaisesRegex(core.CensusStop, "archive_size_or_publisher_md5_mismatch"):
            driver._authenticate(io.BytesIO(stale), registered)
        with self.assertRaisesRegex(core.CensusStop, "exact_zip_central_directory_mismatch"):
            driver._authenticate(io.BytesIO(raw), {**registered, "central_directory_sha256": "0" * 64})
        with self.assertRaisesRegex(core.CensusStop, "exact_zip_member_identity_mismatch"):
            driver._authenticate(io.BytesIO(raw), {**registered, "members": [{**member, "name": "wrong.json"}]})
        with self.assertRaisesRegex(core.CensusStop, "expanded_member_size_or_crc_mismatch"):
            list(driver.expanded_chunks(io.BytesIO(raw), offset, {**member, "crc32": "0" * 8}))
        with self.assertRaisesRegex(core.CensusStop, "expanded_member_size_or_tail_mismatch"):
            list(driver.expanded_chunks(io.BytesIO(raw), offset, {**member, "uncompressed_bytes": member["uncompressed_bytes"] - 1}))

    def test_strict_json_and_framing(self):
        pair = [b'{\"one\":\"\xc3', b'\xa9\"}', b'\n{\"two\":3}\n']
        self.assertEqual(list(driver.documents(pair)), [{"one": "é"}, {"two": 3}])
        for payload in (b'[{\"a\":1,\"a\":2}]', b'[{\"a\":NaN}]', b'[{\"a\":1e999}]',
                        b'[{},]', b'[{}] {}', b'[{\"a\":', b'{\"a\":2}{\"b\":3}', b'[[]]'):
            with self.subTest(payload=payload):
                with self.assertRaises((ValueError, UnicodeError)):
                    list(driver.documents([payload]))

    def test_owner_paths_and_exact_seal_end_to_end(self):
        rows = [candidate(i, "P36" if i <= 3 else "P19") for i in range(1, 7)]
        raw, registered = archive_fixture(rows)
        with TemporaryDirectory() as scratch:
            owner = Path(scratch).resolve()
            archive = owner / registered["archive_name"]
            archive.write_bytes(raw)
            archive.chmod(0o600)
            seal_path = owner / "seal.safe.json"
            out = owner / "census.safe.json"
            book = {"admitted_sample": registered, "limits": {"minimum_structural_triads": 24,
                                                               "minimum_predicates_with_eight_triads_each": 2}}
            bridge = SimpleNamespace(match=lambda *_: set(), coverage=lambda: {})
            with patch.object(driver, "_static_book", return_value=book), patch.object(driver, "load_bridge", return_value=bridge):
                seal_pin = driver.execute(SimpleNamespace(command="seal", archive=archive, output=seal_path))
                args = SimpleNamespace(command="census", archive=archive, output=out, seal=seal_path,
                                       seal_sha256="0" * 64, history=[], legacy_code_dir=owner, nq_manifests=owner,
                                       legacy_history_ledger=owner / "invented", legacy_history_ledger_sha256="d" * 64)
                with self.assertRaisesRegex(core.CensusStop, "owner_commitment_mismatch"):
                    driver.execute(args)
                self.assertFalse(out.exists())
                args.seal_sha256 = seal_pin
                driver.execute(args)
                result = json.loads(out.read_text())
                self.assertEqual(result["census"]["structural_triads_total"], 2)
                self.assertFalse(result["census"]["structural_capacity_gate_passed"])
                self.assertEqual(out.stat().st_mode & 0o777, 0o600)
                with self.assertRaisesRegex(core.CensusStop, "immutable_output_required"):
                    driver.execute(args)


if __name__ == "__main__":
    unittest.main()
