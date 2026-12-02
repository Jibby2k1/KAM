"""Generated reconstruction of the pinned author data shape and tokenizer codebook."""

import argparse
import copy
import json
from pathlib import Path
import tempfile
from itertools import combinations

import project_e399 as p


def rejection(func, expected):
    try:
        func()
    except p.Stop as error:
        assert str(error) == expected, (str(error), expected)
    else:
        raise AssertionError(expected)


def source_answer(text, occurrences):
    all_positions = p.scan_lattice(text)
    return {
        "indices": [f"({all_positions[pos - 1][0]},{all_positions[pos - 1][1]})"
                    for pos in occurrences],
        "spans": [all_positions[pos - 1][2] for pos in occurrences],
    }


def q(text, accepted, alternatives, role=True):
    return {"answer": source_answer(text, accepted),
            "individual_answers": [source_answer(text, selection) for selection in alternatives],
            "is_default_question": role, "cluster_id": "PRIVATE_CLUSTER_DO_NOT_TRANSFER"}


def author_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def dataset():
    first = 'Tess saw rain. Rain stopped.'
    second = 'Éva said "go" then left.'
    return {
        "private-passage-key": {
            "passage": first,
            "events": {"passageID": "te3_PRIVATE_ARTICLE_sentid_01",
                       "answer": ["PRIVATE_EVENT_DO_NOT_TRANSFER"]},
            "question_answer_pairs": {
                "What happened before rain stopped?": q(first, [2, 3], [[2], [], [3]]),
                "Does the passage say a train departs?": q(first, [], [[]], False),
            },
        },
        "private-passage-key-2": {
            "passage": second,
            "events": {"passageID": "te3_PRIVATE_ARTICLE_sentid_02"},
            "question_answer_pairs": {
                "What happened after she said go?": q(second, [7], [[7]], False),
            },
        },
        "private-passage-key-3": {
            "passage": first,
            "events": {"passageID": "te3_ANOTHER_ARTICLE_sentid_0"},
            "question_answer_pairs": {
                "What stopped?": q(first, [5], [[5]], None),
            },
        },
    }


def check_codec(tokenizer, codebook):
    front = "Answer:"
    front_ids = codebook["answer_suffix"]
    cases = [(), *((i,) for i in range(1, 257)), *combinations(range(1, 257), 2),
             tuple(range(1, 33)), tuple(range(225, 257))]
    for selected in cases:
        text = "{" + ",".join(f"{i:03d}" for i in selected) + "}"
        ids = front_ids + p.encoded_answer(codebook, selected)
        expected = front + " " + text
        assert tokenizer.encode(expected, add_special_tokens=False).ids == ids
        assert tokenizer.decode(ids, skip_special_tokens=False) == expected
        assert p.canonical_prediction(text, p.POSITIONS) == selected
        assert len(ids) - len(front_ids) <= 65
    for invalid in (None, "[001]", "{1}", "{001,}", "{001 002}", " {}",
                    "{\u0660\u0660\u0661}", "{001}{}", "{01x}"):
        rejection(lambda: p.canonical_prediction(invalid, p.POSITIONS), "prediction-grammar")
    for invalid in ("{257}", "{000}", "{" + ",".join(f"{i:03d}" for i in range(1, 34)) + "}"):
        rejection(lambda: p.canonical_prediction(invalid, p.POSITIONS), "prediction-range")
    for invalid in ("{001,001}", "{012,001}"):
        rejection(lambda: p.canonical_prediction(invalid, p.POSITIONS), "prediction-order")
    return len(cases)


def check_projection(tokenizer, codebook):
    native_shape = dataset()
    raw = author_bytes(native_shape)
    wire, key, counts = p.project(raw, tokenizer, codebook)
    assert counts["rows"] == 4 and counts["passages"] == 3
    assert counts["article_components"] == 2 and p.secondary_qualified(counts)
    assert [record["component"] for record in key] == [0, 0, 0, 1]
    assert [record["is_default_question"] for record in key] == [True, False, False, None]
    assert key[0]["accepted_position_ids"] == [2, 3]
    assert [a["position_ids"] for a in key[0]["raw_alternatives"]] == [[2], [], [3]]
    assert key[-1]["accepted_position_ids"] == [5]
    for row in wire:
        prompt = tokenizer.decode(row["tokens"][1:], skip_special_tokens=False)
        lines = prompt.splitlines()
        assert sum(bool(p.re.match(r"^[0-9]{3} ", line)) for line in lines) == row["positions"]
        assert prompt.endswith("\nAnswer:")
        assert "PRIVATE" not in prompt
    assert set(wire[0]) == {"ordinal", "tokens", "positions"}
    assert p.geometry(wire) == [{"width": 128, "rows": 4, "batches": 1},
                               {"width": 256, "rows": 0, "batches": 0},
                               {"width": 512, "rows": 0, "batches": 0},
                               {"width": 1024, "rows": 0, "batches": 0}]

    no_annotation = copy.deepcopy(native_shape)
    first = no_annotation["private-passage-key"]
    first["events"]["answer"] = {"changed": "labels completely changed"}
    first_qa = next(iter(first["question_answer_pairs"].values()))
    first_qa["answer"] = source_answer(first["passage"], [1, 5])
    first_qa["individual_answers"] = [source_answer(first["passage"], [6])]
    first_qa["is_default_question"] = False
    new_wire, new_key, _ = p.project(author_bytes(no_annotation), tokenizer, codebook)
    assert new_wire == wire and new_key != key

    first_qa["individual_answers"] = [{"indices": ["(0, 8)"], "spans": [first["passage"][:8]]}]
    _, _, bad_span = p.project(author_bytes(no_annotation), tokenizer, codebook)
    assert bad_span["unrepresented_raw_alternatives"] == 1 and not p.secondary_qualified(bad_span)

    first["passage"] = " ".join("walked" for _ in range(33))
    first["question_answer_pairs"] = {
        "What happened?": q(first["passage"], [1], [list(range(1, 34))])
    }
    _, _, over_cap = p.project(author_bytes(no_annotation), tokenizer, codebook)
    assert over_cap["over_32_raw_alternatives"] == 1 and not p.secondary_qualified(over_cap)

    first["question_answer_pairs"] = {
        "What happened?": q(first["passage"], list(range(1, 34)), [[1]])
    }
    _, _, over_cap = p.project(author_bytes(no_annotation), tokenizer, codebook)
    assert over_cap["over_32_accepted_questions"] == 1 and not p.secondary_qualified(over_cap)

    first["question_answer_pairs"] = {
        "What happened?": q(first["passage"], [1], [[1, 1]])
    }
    rejection(lambda: p.project(author_bytes(no_annotation), tokenizer, codebook), "duplicate-answer-span")
    rejection(lambda: p.project(b'{"a":1,"a":2}', tokenizer, codebook), "duplicate-json-key")
    rejection(lambda: p.project(b'{"a": NaN}', tokenizer, codebook), "nonfinite-json")
    bad_wire = copy.deepcopy(wire)
    bad_wire[0]["gold"] = [2]
    rejection(lambda: p.verify_wire(bad_wire, codebook), "wire-row-schema")
    bad_wire = copy.deepcopy(wire)
    bad_wire[0]["tokens"][4] = p.FIRST_SPECIAL
    rejection(lambda: p.verify_wire(bad_wire, codebook), "wire-token-schema")

    with tempfile.TemporaryDirectory(prefix="e399-generated-only-") as path:
        folder = Path(path)
        native = folder / "generated-source.private"
        p.write_exclusive(native, raw)
        authority = {"bytes": len(raw), "git_blob_sha1": p.git_blob(raw)}
        assert p.read_owner_source(native, authority) == raw
        bad = {**authority, "git_blob_sha1": "0" * 40}
        rejection(lambda: p.read_owner_source(native, bad), "source-exact-git-object")
        native.chmod(0o644)
        rejection(lambda: p.read_owner_source(native, authority), "source-private-local-file")
        p.owner_transaction(folder / "census-only", {"qualified": False})
        assert [file.name for file in (folder / "census-only").iterdir()] == ["source.safe.json"]
        p.owner_transaction(folder / "synthetic-release", {"qualified": True}, {"rows": 4},
                            p.packed(wire), {"rows": key})
        release = folder / "synthetic-release"
        assert {file.name for file in (release / "reader").iterdir()} == {"receipt.json", "wire.json"}
        assert (release / "owner-key.json").stat().st_mode & 0o777 == 0o600
        assert p.unpack((release / "reader/wire.json").read_bytes()) == wire
        rejection(lambda: p.owner_transaction(release, {}), "destination-exists")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    _, tokenizer, codebook = p.load_stage(args.tokenizer)
    cases = check_codec(tokenizer, codebook)
    counts = check_projection(tokenizer, codebook)
    assert p.accepted_span_score((), ()) == (1.0, True)
    assert p.accepted_span_score((2,), (2, 3)) == (2 / 3, False)
    print(p.packed({"checked_codebook_roundtrips": cases, "generated_census": counts,
                    "generated_protocol_pass": True, "author_primary_qualified": False,
                    "native_source_read": False}).decode(), end="")


if __name__ == "__main__":
    main()
