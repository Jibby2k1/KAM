"""Invented historical inputs covering the optional reservation projection."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from project_history import (
    GEN_ROLE, HOTPOT_ROLE, MUSIQUE_MEMBER, NQ_ROLE, capsule, evidence_fit, nq_rows_projection,
    project_hotpot, project_passage_role, publish, raw_digest, recover_musique, signed_json,
)
from source_components import Key, Reservation, SourceRow, article_keys, build_components, legacy_title


TEST_PIN = "a" * 64
OTHER_PIN = "b" * 64
WITNESS = "The fictional collection kept this unique passage for future readers."
OTHER_SENTENCE = "The city preserved a unique source sentence in its archive."
QUEST = "Who kept the fictional passage?"


def fake_nq(i, doc_body=(WITNESS,), title="Fictional Collection"):
    words = ["<P>", *doc_body, "</P>"]
    return {
        "id": str(i), "question": {"text": QUEST},
        "document": {"title": title, "tokens": {"token": words, "is_html": [True, *[False] * len(doc_body), True]}},
        "annotations": {"long_answer": [{"start_token": 0, "end_token": len(words), "candidate_index": 0}]},
    }


def anchors(row, alias=None):
    ids = article_keys(publisher_id=row["id"], page=alias or row["document"]["title"], question=row["question"]["text"])
    return {key for key in ids if key.namespace in ("nq_id", "legacy_title", "legacy_query_words")} | {
        Key("legacy_input_tokens", TEST_PIN)
    }


def toy_library():
    return {
        "id": "fictional_cross_source_1", "question": QUEST, "answerable": True, "answer": "private target",
        "paragraphs": [
            {"idx": 0, "title": "Fictional Collection", "paragraph_text": WITNESS, "is_supporting": True},
            {"idx": 1, "title": "Historical Office", "paragraph_text": OTHER_SENTENCE, "is_supporting": True},
            {"idx": 2, "title": "Comic Inventory", "paragraph_text": "A retained passage about another subject.", "is_supporting": False},
        ],
    }


class HistoryProjectionFixture(unittest.TestCase):
    def test_nq_source_join_conflicts_are_partial(self):
        first, ambiguous, bad = fake_nq(1), fake_nq(2), fake_nq(3)
        conflicting = fake_nq(2, ("This is a different body for the same source identifier.",))
        roster = {r["id"]: anchors(r, "Unexpected title" if r == bad else None) for r in (first, ambiguous, bad)}
        p = nq_rows_projection([first, deepcopy(first), ambiguous, conflicting, bad], roster, (TEST_PIN,))
        self.assertEqual(p.role, NQ_ROLE)
        self.assertEqual(p.status, "partial_projection")
        self.assertEqual(len(p.records), 1)
        self.assertEqual(p.counts["conflicting_historical_source_ids"], 1)
        self.assertEqual(p.counts["unresolved_ids_with_identity_mismatch"], 1)
        self.assertEqual(p.counts["rows_with_conservative_whole_witness_sentence"], 1)
        expected = article_keys(page="Fictional Collection", witnessed_sentences=[WITNESS])
        self.assertTrue(expected <= p.records[0])
        two_sentences = fake_nq(4, ("This is a distinct associated longer paragraph.", OTHER_SENTENCE))
        p = nq_rows_projection([two_sentences], {"4": anchors(two_sentences)}, (TEST_PIN,))
        self.assertEqual(p.status, "verified_projection")
        self.assertEqual(p.counts["rows_with_conservative_whole_witness_sentence"], 0)

    def test_retained_hotpot_context_but_only_author_ordinals_are_witnesses(self):
        titles = ["Fictional Collection", "Historical Office", "Unrelated Chronicle"]
        bodies = [WITNESS, OTHER_SENTENCE, "Another complete passage that is not annotated."]
        case = {"id": "private-hotpot-row", "cohort": "linked", "titles": titles,
                "passages": [f"{t}. {body}" for t, body in zip(titles, bodies, strict=True)], "question": QUEST}
        manifest = {"protocol": "kam-live-token-transfer-v1", "counts": {"linked": 1},
                    "cases": [{"id": case["id"], "cohort": "linked",
                               "titles": [sha256(legacy_title(t).encode()).hexdigest() for t in titles]}]}
        native = {"id": case["id"], "question": QUEST,
                  "context": {"title": titles, "sentences": [[b] for b in bodies]},
                  "supporting_facts": {"title": titles[:2], "sent_id": [0, 0]}}
        p = project_hotpot([case], manifest, [native], (TEST_PIN,), {"linked": 1})
        self.assertEqual((p.role, p.status), (HOTPOT_ROLE, "verified_projection"))
        self.assertEqual([sorted(k.namespace for k in keys).count("witness_exact") for keys in p.records], [0, 1, 1, 0])
        partial = project_hotpot([case], manifest, [], (TEST_PIN,), {"linked": 1})
        self.assertEqual(partial.status, "partial_projection")
        self.assertEqual(partial.counts["informative_publisher_witness_sentences"], 0)
        native["context"]["sentences"][1][0] = "source text differs"
        with self.assertRaisesRegex(ValueError, "source body"):
            project_hotpot([case], manifest, [native], (TEST_PIN,), {"linked": 1})

    def test_generation_member_and_optional_outputs_are_exact_and_separated(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            temp = root / "fictional.zip"
            row = toy_library()
            member = (json.dumps(row) + "\n").encode()
            with ZipFile(temp, "w") as archive:
                archive.writestr(MUSIQUE_MEMBER, member)
            spec = {"cases": [{"id": row["id"]}], "gold_member_sha256": sha256(member).hexdigest()}
            reserved = recover_musique(temp, raw_digest(temp), spec, TEST_PIN)
            self.assertEqual(reserved.role, GEN_ROLE)
            self.assertEqual(reserved.counts["retained_passages"], 3)
            self.assertNotIn("witness_exact", {key.namespace for group in reserved.records for key in group})
            control = project_passage_role("twowiki_natural_fit64", [row], (OTHER_PIN,), 1, require_two_gold=True)
            control_safe, audit = capsule([control, reserved], {"twowiki_native_forward_167": "not_reconstructible"})
            self.assertEqual(len(control_safe["entries"]), 8)
            self.assertNotIn(row["id"], str(control_safe))
            self.assertNotIn(row["answer"], str(control_safe))
            self.assertNotIn(WITNESS, str(audit))
            self.assertNotIn("keys", str(audit).split("distinct_keys_by_namespace")[0])
            self.assertEqual(control_safe["unavailable"], [
                {"role": "twowiki_native_forward_167", "reason": "not_reconstructible"}])
            spec["gold_member_sha256"] = TEST_PIN
            with self.assertRaisesRegex(ValueError, "publisher member"):
                recover_musique(temp, raw_digest(temp), spec, TEST_PIN)
            destination = root / "owner-output"
            publish(destination, control_safe, audit)
            for name in ("extra-history.private.json", "coverage.safe.json"):
                self.assertEqual(stat.S_IMODE((destination / name).stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o700)
            safe = json.loads((destination / "coverage.safe.json").read_bytes())
            self.assertEqual(safe["private_ledger_sha256"], raw_digest(destination / "extra-history.private.json"))
            with self.assertRaisesRegex(ValueError, "commitment"):
                signed_json(destination / "extra-history.private.json", TEST_PIN)

    def test_typed_evidence_fingerprints_can_block_fresh_component(self):
        title = "Recovered legacy title"
        question = "Is this source known"
        doc_hash = sha256(legacy_title(title).encode()).hexdigest()
        query_hash = sha256(question.casefold().encode()).hexdigest()
        p = evidence_fit({"questions": [{"id": "historic-speaker", "question_sha256": query_hash,
                                         "evidence_title_sha256": [doc_hash, TEST_PIN, OTHER_PIN]}]}, TEST_PIN, count=1)
        ledger, _ = capsule([p], {})
        reservations = [Reservation(row["role"], frozenset(Key(*pair) for pair in row["keys"]))
                        for row in ledger["entries"]]
        fresh = SourceRow("opaque", "55", article_keys(publisher_id=55, page=title, question="different query"))
        components = build_components([fresh], reservations)
        self.assertEqual(components[0].roles, frozenset(("hotpot_reader_evidence_fit",)))


if __name__ == "__main__":
    unittest.main()
