"""Use invented publisher cases to exercise component, selection and source lock."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cohort
from compile_source import REQUIRED_ROLES, ROLE_MANIFEST, history_keys
import issue
import render
from tag_hotpot_evidence import ROLES


def candidate(number, linked=True):
    titles = [f"Harbor Library {number}", f"Ada Vale {number}", f"Lina West {number}"]
    context = {titles[0]: ["The library invited "+titles[1]+(" and "+titles[2] if linked else "")+" to speak.",
                           "The blue shelves line the south wall.", "Visitors can read during the week."],
               titles[1]: [f"{titles[1]} was born in Norby."], titles[2]: [f"{titles[2]} was born in Verne."]}
    row = {"id": f"generated-{number}", "answer": "Norby",
           "question": f"Where was the first of the guests born in library collection {number}?",
           "context": {"title": titles, "sentences": [context[name] for name in titles]},
           "supporting_facts": {"title": titles[:2], "sent_id": [0, 0]}}
    return cohort.Candidate.from_publisher(row, (*titles, "linked" if linked else "unlinked"))


def literal(term, text):
    return bool(render.mentions(term, text))


class SourceFixture(unittest.TestCase):
    def test_full_transitive_component_exclusion_before_nominating_rows(self):
        start, connector, far, clear = (candidate(i) for i in range(4))
        rows = [
            replace(start, keys=frozenset({"old", "first-edge"})),
            replace(connector, keys=frozenset({"first-edge", "second-edge"})),
            replace(far, keys=frozenset({"second-edge"})),
            clear,
        ]
        graph, bad = cohort.components(rows, {"old"})
        self.assertEqual(sorted(map(len, graph.values())), [1, 3])
        kept, audit = cohort.select(rows, graph, bad, set(), {2: True, 3: True})
        self.assertEqual(kept, [3])
        self.assertEqual(audit["reserved_components"], 1)
        kept, audit = cohort.select(rows, graph, set(), {1}, {2: True, 3: True})
        self.assertEqual(kept, [3])
        self.assertEqual(audit["training_overlap_components"], 1)

    def test_identity_joins_exact_phrase_alias_and_article_body(self):
        phrase = "This exact distinctive sentence has eight different words here."
        keys_a = cohort.keys_for("left", "Typed Question?", (("Harbor_Library (West)", [phrase]),))
        keys_b = cohort.keys_for("right", "typed question", (("Harbor Library", [phrase, "Another line."]),))
        self.assertEqual(len(keys_a & keys_b), 3)
        unrelated = cohort.keys_for("other", "Other question", (("Unrelated", ["A short phrase."]),))
        self.assertEqual(keys_a & unrelated, set())

    def assemble(self, candidates, history_ready=True):
        def fake_training(rows, rendered):
            return set(), {"fixture": len(rows), "rendered": len(rendered)}

        return issue.assemble(candidates, set(), self.tokenizer, literal, fake_training,
                              authority="a"*64, protocol="b"*64, source_plan="c"*64, secret=b"i"*32,
                              history_ready=history_ready)

    def test_fresh_lock_is_reproducible_and_does_not_publish_private_keys_early(self):
        candidates = [candidate(i, i % 4 == 0) for i in range(52)]
        source, issued = self.assemble(candidates)
        equal_source, equal_issued = self.assemble(candidates[::-1])
        self.assertEqual(source, equal_source)
        self.assertEqual(issued, equal_issued)
        self.assertTrue(source["decisions"]["redaction_source_passed"])
        self.assertEqual(source["eligibility"]["redaction_eligible_by_native_link"], {"linked": 13, "unlinked": 39})
        self.assertEqual(len(issued[0]["rows"]), 312)
        with TemporaryDirectory() as scratch:
            out = Path(scratch)
            args = SimpleNamespace(mode="preflight", preflight_sha256=None, out=out)
            pin = issue.publish(args, source, issued)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["source-preflight.safe.json"])
            args.mode = "release"
            args.preflight_sha256 = "0"*64
            with self.assertRaisesRegex(ValueError, "reproduced passing source"):
                issue.publish(args, source, issued)
            args.preflight_sha256 = pin
            issue.publish(args, source, issued)
            root = out/"hotpot-bridge-source-release"
            self.assertTrue((root/"worker/wire.private.json").is_file())
            self.assertTrue((root/"owner/orientation.private.json").is_file())
            self.assertNotIn("generated-", (out/"source-preflight.safe.json").read_text())

    def test_small_cohort_and_incomplete_history_stop_before_issuance(self):
        candidates = [candidate(i, i % 4 == 0) for i in range(48)]
        source, issued = self.assemble(candidates[:-1])
        self.assertIsNone(issued)
        self.assertFalse(source["decisions"]["redaction_geometry_passed"])
        source, issued = self.assemble(candidates, history_ready=False)
        self.assertTrue(source["decisions"]["redaction_geometry_passed"])
        self.assertFalse(source["decisions"]["redaction_source_passed"])
        self.assertIsNone(issued)

    def test_required_history_role_cannot_silently_disappear(self):
        roles = {role: {"status": "unresolved", "file": None, "sha256": None} for role in REQUIRED_ROLES}
        lock = {"study": ROLE_MANIFEST, "source_role": cohort.ROLE, "roles": roles}
        with TemporaryDirectory() as name:
            path = Path(name)/"authority.private.json"
            from native_contract import write_once
            write_once(path, lock)
            hashes, audit = history_keys(path, issue.digest(lock))
            self.assertEqual(hashes, set())
            self.assertEqual(set(audit["unresolved_roles"]), REQUIRED_ROLES)
            path.unlink()
            del roles["native_sentence_refit_v1"]
            write_once(path, lock)
            with self.assertRaisesRegex(ValueError, "omits a required role"):
                history_keys(path, issue.digest(lock))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    for name, stamp in (("tokenizer.json", render.TOKENIZER), ("tokenizer_config.json", render.TOKENIZER_CONFIG)):
        if sha256((args.tokenizer/name).read_bytes()).hexdigest() != stamp:
            raise ValueError("fixture tokenizer differs from frozen Llama assets")
    SourceFixture.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    unittest.main(argv=[__file__])
