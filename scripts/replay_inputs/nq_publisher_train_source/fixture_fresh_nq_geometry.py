"""Invented inputs with the archived helper code. Optional real tokenizer, no model."""
from argparse import ArgumentParser
import ast
from bisect import bisect_left, bisect_right
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import unittest

from fresh_nq_geometry import ARCHIVED_MODULES, ArchivedHelpers, REASONS, ids_sha, render_candidate
from train_annotation import qualify_annotation


ROOT = Path("/private/tmp/kam-dec01-public.qux912")
TOKENIZER_SHA = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_SHA = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"


def get_code(repo, relative, expected, names, environment):
    """Execute only the exact pure functions in an authenticated helper file."""
    path = repo / relative
    payload = path.read_bytes()
    if expected and sha256(payload).hexdigest() != expected:
        raise ValueError("unexpected archived fixture source")
    functions = []
    for node in ast.parse(payload).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            functions.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id in names for x in node.targets):
            functions.append(node)
    if len(functions) != len(names):
        raise ValueError("missing selected archived functions")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), environment)


def archived_fixture(repo, real_tokenizer=False):
    env = {"bisect_left": bisect_left, "bisect_right": bisect_right, "keyed": ids_sha}
    import re
    env["re"] = re
    get_code(repo, "scripts/audit_kam_natural_data.py", ARCHIVED_MODULES["audit_kam_natural_data"], {"words"}, env)
    modules = [
        ("scripts/audit_kam_qasper_open_answer.py", "audit_kam_qasper_open_answer", {"prompt", "REPLY", "normalize", "span_in"}),
        ("scripts/prepare_kam_qasper_sufficiency.py", "prepare_kam_qasper_sufficiency", {"intervals"}),
        ("scripts/prepare_kam_nq_evidence_edits.py", "prepare_kam_nq_evidence_edits",
         {"union", "exclude", "candidates", "token_geometry", "matched_edit"}),
    ]
    for pathname, module, selected in modules:
        get_code(repo, pathname, ARCHIVED_MODULES.get(module), selected, env)
    original = {}
    get_code(repo, "scripts/replay_inputs/nq_upstream_development/issuer/issue_nq_capsule.py",
             ARCHIVED_MODULES["issue_nq_capsule"],
             {"IntegrityError", "Ineligible", "JOIN_LABEL", "REASONS", "TARGET_LIMIT", "require", "omit", "words",
              "encode", "decode", "question_receiver", "continuation"}, original)
    return ArchivedHelpers(*(env[k] for k in ("prompt", "token_geometry", "matched_edit")),
                           *(original[k] for k in ("encode", "decode", "question_receiver", "continuation")),
                           (original["Ineligible"],), (original["IntegrityError"],), real_tokenizer)


class CharacterTokenizer:
    all_special_ids = ()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<<BOS>><<USER>>\n\n" + messages[0]["content"] + "<<EOT>><<ASSISTANT>>\n\n"

    def __call__(self, text, **_):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, values, **_):
        return "".join(map(chr, values))


class PrefixDrift(CharacterTokenizer):
    def __call__(self, text, **kw):
        result = super().__call__(text, **kw)
        if text.endswith("Zürich Élan"):
            result["input_ids"][0] += 1
        return result


def invented(filler_size=800):
    pieces = (
        [("<html>", True), ("<body>", True), ("<p>", True)]
        + [(("x", "a", "x", "b")[i % 4], False) for i in range(filler_size)]
        + [("</p>", True)]
    )
    witness_start = len(pieces)
    pieces += [("<p>", True), ("Archive", False), ("notes", False), ("name", False),
               ("Zürich", False), ("Élan", False), ("the", False), ("winner.", False), ("</p>", True)]
    witness_stop = len(pieces)
    pieces += (
        [("<p>", True)]
        + [(("y", "c", "y", "d")[i % 4], False) for i in range(filler_size)]
        + [("</p>", True), ("</body>", True), ("</html>", True)]
    )
    tokens = []
    cursor = 0
    for i, (text, markup) in enumerate(pieces):
        if i:
            cursor += 1
        end = cursor + len(text.encode("utf-8"))
        tokens.append({"token": text, "html_token": markup, "start_byte": cursor, "end_byte": end})
        cursor = end

    def span(lo, hi):
        return {"start_token": lo, "end_token": hi, "start_byte": tokens[lo]["start_byte"],
                "end_byte": tokens[hi - 1]["end_byte"]}

    witness = span(witness_start, witness_stop)
    return {
        "example_id": 90210,
        "document_html": " ".join(text for text, _ in pieces),
        "document_tokens": tokens, "document_title": "Invented awards",
        "document_url": "https://en.wikipedia.org/wiki/Invented_awards?oldid=123",
        "question_text": "Who won in the archive?",
        "question_tokens": ["Who", "won", "in", "the", "archive", "?"],
        "long_answer_candidates": [witness | {"top_level": True}],
        "annotations": [{
            "annotation_id": 1234567, "yes_no_answer": "NONE",
            "long_answer": witness | {"candidate_index": 0},
            "short_answers": [span(witness_start + 4, witness_start + 6)],
        }],
    }


class FreshGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = archived_fixture(ROOT)

    def test_exact_native_replay_in_both_invented_bands(self):
        for size, expected_band in ((800, "2k-4k"), (1200, "4k-8k")):
            row = invented(size)
            tok = CharacterTokenizer()
            audited = qualify_annotation(row)
            reason, result = render_candidate(row, tok, self.helpers, witness=audited)
            self.assertEqual(reason, "eligible")
            self.assertEqual(result["band"], expected_band)
            self.assertEqual(result["target"], list(map(ord, "Zürich Élan")))
            self.assertEqual(result["target_sha256"], ids_sha(result["target"]))
            self.assertEqual(result["geometry"]["canonical_visible_alias_counts"], [1, 0, 1])
            answer = result["geometry"]["annotated_answer"]
            self.assertEqual(answer["source"]["first_byte"], audited.short_answer.first_byte)
            self.assertNotEqual(answer["source"]["first_byte"], answer["article_utf8_bytes"][0])
            self.assertEqual(answer["article_utf8_bytes"][1] - answer["article_utf8_bytes"][0],
                             len("Zürich Élan".encode("utf-8")))
            views = result["views"]
            receiver = result["receiver"]
            self.assertEqual(tok.decode([views["intact"][receiver]]), "?")
            self.assertTrue(all(view[receiver:] == views["intact"][receiver:] for view in views.values()))
            for world, view in views.items():
                self.assertEqual(len(view), result["prompt_width"])
                self.assertEqual(ids_sha(view), result["views_sha256"][world])
            positions = result["geometry"]["edits_relative_to_intact_article"]
            left, right = positions["donor"]["prompt_tokens"]
            donor = views["intact"][left:right]
            for name in ("removed", "sham"):
                a, b = positions[name]["prompt_tokens"]
                self.assertEqual(views[name][a:b], donor)
                self.assertEqual(views[name][:a], views["intact"][:a])
                self.assertEqual(views[name][b:], views["intact"][b:])

    def test_coarse_rejections_are_fixed_and_no_second_nomination(self):
        tok = CharacterTokenizer()
        row = invented()
        self.assertEqual(render_candidate(invented(20), tok, self.helpers), ("native_prompt_width", None))
        self.assertEqual(render_candidate(invented(2400), tok, self.helpers), ("native_prompt_width", None))
        self.assertEqual(render_candidate(row, PrefixDrift(), self.helpers), ("target_continuation_mismatch", None))
        calls = []

        def broken_nomination(tokenizer, intact, areas, body, aliases):
            calls.append(1)
            status, edited = self.helpers.matched_edit(tokenizer, intact, areas, body, aliases)
            self.assertEqual(status, "eligible")
            edited["views"]["removed"][-1] += 1
            return status, edited

        rewritten = replace(self.helpers, matched_edit=broken_nomination)
        self.assertEqual(render_candidate(row, tok, rewritten), ("native_edit_replay", None))
        self.assertEqual(calls, [1])

        def misleading_decoder(tokenizer, values):
            text = self.helpers.decode(tokenizer, values)
            return text.replace("Invented awards", "Other award") if "Zürich Élan" not in text else text

        rewritten = replace(self.helpers, decode=misleading_decoder)
        self.assertEqual(render_candidate(row, tok, rewritten), ("native_edit_replay", None))
        self.assertIn("whole_visible_alias_mismatch", REASONS)


def check_registered_tokenizer(folder, repo):
    from transformers import AutoTokenizer

    for name, pin in {"tokenizer.json": TOKENIZER_SHA, "tokenizer_config.json": TOKENIZER_CONFIG_SHA}.items():
        if sha256((folder / name).read_bytes()).hexdigest() != pin:
            raise ValueError("unexpected real tokenizer bytes")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    helpers = archived_fixture(repo, real_tokenizer=True)
    report = {}
    for size in (1300, 2400):
        row = invented(size)
        reason, result = render_candidate(row, tok, helpers)
        report[size] = (reason, result["prompt_width"] if result else None)
        if result:
            assert result["geometry"]["canonical_visible_alias_counts"] == [1, 0, 1]
    print(f"Invented sources rendered by pinned tokenizer: {report}")
    assert all(reason == "eligible" for reason, _ in report.values())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--registered-tokenizer", type=Path)
    args = parser.parse_args()
    ROOT = args.repo
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(FreshGeometryTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.registered_tokenizer:
        check_registered_tokenizer(args.registered_tokenizer, args.repo)
