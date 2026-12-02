"""Generated independent QuAIL-format and real-tokenizer projection checks."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import project_e403 as p


def fails(function, reason):
    try:
        function()
    except p.Stop as error:
        assert str(error) == reason, (str(error), reason)
    else:
        raise AssertionError(reason)


def generated():
    carrier = 'Later, Ada wrote "go".\nÉmile left before dawn.'
    rows = [
        {"id": "fixture1_0", "context_id": "narrative genre", "question_id": "0", "context": carrier,
         "question": 'Who left first?', "answers": ["Ada", "Émile", "both", "neither"],
         "metadata": {"author": "OWNER ONLY", "title": None, "url": None}},
        {"id": "fixture1_01", "context_id": "narrative genre", "context": carrier, "question_id": "01",
         "question": "When did someone write?", "answers": ["later", "early", "early", "neither"]},
        {"id": "fixture2_2", "context_id": "narrative genre", "context": "Bea was delayed. Later she started.",
         "question": "Did Bea start?", "answers": ["yes", "no", "never", "unclear"],
         "domain": "OWNER DOMAIN", "question_type": "Temporal_order"},
    ]
    return rows, b"".join(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n" for r in rows)


def main():
    cli = ArgumentParser()
    cli.add_argument("--tokenizer", type=Path, required=True)
    args = cli.parse_args()
    lock = p.stage()
    tokenizer = p.tokenizer_for(args.tokenizer, lock)
    source_rows, raw = generated()
    items = p.parse(raw, rich=False, questions=3, contexts=2, components=2)
    wire, index = p.build(items, tokenizer)
    assert [x["component"] for x in index] == [0, 0, 1]
    assert [x["author_id"] for x in index] == ["fixture1_0", "fixture1_01", "fixture2_2"]
    assert [x["context_id"] for x in index] == ["fixture1", "fixture1", "fixture2"]
    assert [x["author_component"] for x in index] == [0, 0, 1]
    assert len(wire) == 12
    assert [row["mode"] for row in wire[:4]] == list(p.MODES)
    decode = lambda i: tokenizer.decode(wire[i]["tokens"][1:], skip_special_tokens=False)
    full, mirror, hide, hide_mirror = (decode(j) for j in range(4))
    assert full.replace("\n" + json.dumps(items[0].context, ensure_ascii=False), "", 1) == hide
    assert mirror.replace("\n" + json.dumps(items[0].context, ensure_ascii=False), "", 1) == hide_mirror
    assert 'A. "Ada"' in full and 'C. "Ada"' in mirror
    assert 'B. "Émile"' in full and 'D. "Émile"' in mirror
    assert full.count("Answer:") == 1
    assert "OWNER" not in full and "fixture1_0" not in full and "narrative genre" not in full
    mutants = [replace(x, domain="private type", question_type="private kind") for x in items]
    mutated_wire, mutated_index = p.build(mutants, tokenizer)
    assert wire == mutated_wire and index != mutated_index
    fails(lambda: p.build([replace(items[0], gold=1), *items[1:]], tokenizer), "nonblind-items")
    geometry = p.geometry(wire, 3)
    assert sum(cell["rows"] for cell in geometry) == 12
    fails(lambda: p.geometry([wire[1], wire[0], *wire[2:]], 3), "complete-wire-identity")
    assert p.outputs(p.digest(raw), p.blob(raw), len(raw), items, wire, index,
                     lock["reader"]["tokenizer_files"])[0][0].name == "source.safe.json"

    def altered(position, **fields):
        updated = [*source_rows]
        updated[position] = {**updated[position], **fields}
        return b"".join(p.encode(row) for row in updated)

    cases = [
        (altered(0, correct_answer_id=0), "author-record-fields"),
        (altered(0, role="challenge"), "author-record-fields"),
        (altered(0, answers=["yes", "no"]), "author-answer-positions"),
        (altered(0, question_id="wrong"), "author-id-alignment"),
        (altered(0, context_id=3), "source-text-type"),
        (altered(1, id=source_rows[0]["id"]), "author-question-id"),
        (altered(1, context="mismatched context"), "author-context-component"),
        (raw + b"\n", "official-row-denominator-or-line-bound"),
        (raw.replace(b'"id": "fixture1_0"', b'"id": "x", "id": "fixture1_0"'), "duplicate-json-key"),
    ]
    for changed, reason in cases:
        fails(lambda: p.parse(changed, rich=False, questions=3, contexts=2, components=2), reason)
    repeated = altered(2, context=source_rows[0]["context"])
    fails(lambda: p.parse(repeated, rich=False, questions=3, contexts=2, components=2),
          "author-context-denominator")
    repeated_items = p.parse(repeated, rich=False, questions=3, contexts=2, components=1)
    _, repeated_index = p.build(repeated_items, tokenizer)
    assert [x["component"] for x in repeated_index] == [0, 0, 0]
    assert [x["author_component"] for x in repeated_index] == [0, 0, 1]
    special = altered(0, question="This carries <|end_of_text|>.")
    fails(lambda: p.build(p.parse(special, rich=False, questions=3, contexts=2, components=2), tokenizer),
          "reader-width-or-special-id")
    with tempfile.TemporaryDirectory(prefix="e403-generated-") as d:
        folder = Path(d)
        data = folder / "generated.jsonl"
        data.write_bytes(raw)
        data.chmod(0o600)
        authority = {"bytes": len(raw), "git_blob_sha1": p.blob(raw)}
        assert p.author_bytes(data, authority) == raw
        fails(lambda: p.author_bytes(data, {**authority, "git_blob_sha1": "0" * 40}),
              "author-object-binding")
        packages = p.outputs(p.digest(raw), p.blob(raw), len(raw), items, wire, index,
                             lock["reader"]["tokenizer_files"])
        p.store_outputs(folder / "owner", packages)
        assert {f.name for f in (folder / "owner/reader-stage").iterdir()} == {
            "blind-wire.json", "reader-receipt.json"}
        assert (folder / "owner/owner-private/dev-index.private.json").stat().st_mode & 0o777 == 0o600
        fails(lambda: p.store_outputs(folder / "owner", packages), "owner-output-must-be-fresh")
    print(p.encode({"generated_source_fixture_pass": True, "generated_rows": 3, "modes": list(p.MODES),
                    "real_pinned_tokenizer": True, "exact_duplicate_context_regression": True,
                    "source_or_key_body_opened": False}).decode(), end="")


if __name__ == "__main__":
    main()
