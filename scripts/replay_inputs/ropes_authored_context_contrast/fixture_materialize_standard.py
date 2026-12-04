"""Check generated owner/reader separation and the exact standard source schema."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import materialize_standard as materialize
from source_census import Row, SourceError


def raises_source_error(function):
    try:
        function()
    except SourceError:
        return
    raise AssertionError("Expected a custody failure")


def fixture_pairs():
    pairs, components, reserved, original_answers, edited_answers = [], [], [], {}, {}
    for i in range(materialize.PAIR_COUNT):
        id_ = f"generated-pair-{i}"
        question = f"Which of the two cases, indexed {i}, contains a larger object?"
        background = "Larger objects cast larger shadows in this generated fixture."
        pairs.append((
            Row("original", id_, question, background, "Object one is larger than object two."),
            Row("edit", id_, question, background, "Object two is larger than object one at noon."),
        ))
        old = i < materialize.RESERVED_PAIRS
        components.append(i % 76 if old else 76 + (i - materialize.RESERVED_PAIRS) % 21)
        reserved.append(old)
        original_answers[id_] = ("fixture first gold", "fixture first alternate gold")
        edited_answers[id_] = ("fixture edited gold",)
    return pairs, components, reserved, (original_answers, edited_answers)


def fake_encode(row):
    return [42] * len(row.situation.split()) + [10 + len(row.question) % 10]


def check_packets():
    pairs, components, reserved, labels = fixture_pairs()
    blind, gold = materialize.render_roles(pairs, components, reserved, labels, fake_encode, 100)
    receipt, wire, owner = materialize.packets(blind, gold, {"original": "a" * 64, "edit": "b" * 64})
    assert set(receipt) == {"study", "protocol_sha256", "e314_lock_sha256", "source_census_sha256", "pairs",
                            "paired_components", "author_members_sha256", "blind_wire_sha256", "gold_sha256", "geometry"}
    assert receipt["pairs"] == 974 and receipt["paired_components"] == 97
    assert set(blind[0]) == {"ordinal", "tokens"} and len(blind) == 1948
    assert [row["ordinal"] for row in blind] == list(range(1948))
    assert blind[0]["tokens"] == fake_encode(pairs[0][0]) and blind[1]["tokens"] == fake_encode(pairs[0][1])
    assert set(gold) == {"study", "protocol_sha256", "rows"} and len(gold["rows"]) == 974
    assert set(gold["rows"][0]) == {"ordinal", "id", "component", "history_reserved", "edit_pattern", "original_answers", "edited_answers"}
    assert gold["rows"][0]["original_answers"] == list(labels[0][pairs[0][0].id])
    assert gold["rows"][0]["edited_answers"] == list(labels[1][pairs[0][1].id])
    assert gold["rows"][0]["edit_pattern"] == "situation"
    assert receipt["geometry"] == {"rows": 1948, "batches": 244, "full_batches": 243, "tail_batch_size": 4,
                                  "min_native_prompt_tokens": 8, "max_native_prompt_tokens": 10,
                                  "physical_batch_width_histogram": [[4, 10, 1], [8, 8, 121], [8, 10, 122]]}
    assert receipt["blind_wire_sha256"] == sha256(wire).hexdigest()
    assert receipt["gold_sha256"] == sha256(owner).hexdigest()
    assert all(word not in wire for word in (b"pair-", b"fixture", b"component", b"source", b"gold"))
    changed_labels = ({key: ("modified label",) for key in labels[0]}, labels[1])
    blind_changed, owner_changed = materialize.render_roles(pairs, components, reserved, changed_labels, fake_encode, 100)
    assert materialize.serialized(blind_changed) == wire and materialize.serialized(owner_changed) != owner
    raises_source_error(lambda: materialize.render_roles(pairs[:1], components[:1], reserved[:1], labels, lambda row: [100], 100))
    invalid_labels = ({pairs[0][0].id: ()}, labels[1])
    raises_source_error(lambda: materialize.render_roles(pairs[:1], components[:1], reserved[:1], invalid_labels, fake_encode, 100))
    return receipt, wire, owner


def check_custody(receipt, wire, owner):
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "sealed"
        pin = materialize.write_custody(root, receipt, wire, owner)
        inference = root / "inference"
        scorer = root / "scorer"
        assert {p.name for p in inference.iterdir()} == {"source-receipt.json", "blind-wire.json"}
        assert {p.name for p in scorer.iterdir()} == {"gold.json"}
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o700 for p in (root, inference, scorer))
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for folder in (inference, scorer) for p in folder.iterdir())
        assert (inference / "blind-wire.json").read_bytes() == wire and (scorer / "gold.json").read_bytes() == owner
        assert sha256((inference / "source-receipt.json").read_bytes()).hexdigest() == pin
        assert json.loads((inference / "source-receipt.json").read_bytes()) == receipt
        try:
            materialize.write_custody(root, receipt, wire, owner)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing custody was overwritten")


def check_exact_renderer(reference, tokenizer_path):
    from transformers import AutoTokenizer

    encode, vocab = materialize.pinned_encoder(reference, tokenizer_path)
    standalone_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    sample = Row("original", "fixture-id", "Which one?", "A role.\nA second line.", "It was moved. ")
    content = "Read the background and situation. Answer the question with a short answer only.\n\nBackground:\nA role.\nA second line.\n\nSituation:\nIt was moved. \n\nQuestion:\nWhich one?"
    expected = standalone_tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                        add_generation_prompt=True, return_dict=False)
    assert encode(sample) == expected and vocab == len(standalone_tokenizer)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e314-reference", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    check_custody(*check_packets())
    check_exact_renderer(args.e314_reference, args.tokenizer)
    print("Generated role separation, mixed B8/B4 geometry, mode and exact E314 tokenizer checks passed.")
