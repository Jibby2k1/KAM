"""Exercise authenticated custody and source-to-token masking using invented assets."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from qualify_evidence_token_masks import (
    ARCHIVE_STUDY, BUNDLE, MASK_FILE, SAFE_FILE, STUDY, Pins, QualificationError,
    encode, qualify, token_sha256,
)


class NativeShapeParquet:
    def __init__(self, path):
        self.rows = json.loads(path.read_bytes())

    def iter_batches(self, *, batch_size, columns):
        assert batch_size == 1024 and columns == ["id", "context", "supporting_facts"]
        projected = [{name: row[name] for name in columns} for row in self.rows]
        yield SimpleNamespace(to_pylist=lambda: projected[:1])
        yield SimpleNamespace(to_pylist=lambda: projected[1:])


class CharacterTokenizer:
    is_fast = True
    truncation_side = "right"

    def encode(self, text, *, add_special_tokens=False, truncation=False, max_length=None):
        assert not add_special_tokens
        tokens = list(map(ord, text))
        return tokens[:max_length] if truncation else tokens

    def decode(self, tokens, *, clean_up_tokenization_spaces=True):
        return "".join(map(chr, tokens))

    def __call__(self, prompt, *, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": self.encode(prompt), "offset_mapping": [(i, i + 1) for i in range(len(prompt))]}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert messages[0]["role"] == "user" and not tokenize and add_generation_prompt
        return "<chat>" + messages[0]["content"] + "<assistant>"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_bytes(encode(value))
    return file_hash(path)


def make_case(identifier, cohort, truncate=False):
    titles = [identifier + suffix for suffix in (" Annals", " Orion Beacon", " Errata")]
    earlier, gold, foil = titles
    later = "Filler " * 48 if truncate else "An ordinary detail."
    sentences = [[f"The register mentions {gold}.", "Earlier detail."],
                 ["The winning mark was Saffron.", later, "The second attested detail."],
                 ["Untargeted words in a foil."]]
    question = "Which mark belonged to the earlier record?"
    passages = [title + ". " + " ".join(lines) for title, lines in zip(titles, sentences, strict=True)]
    case = {"id": identifier, "cohort": cohort, "titles": titles, "question": question, "passages": passages,
            "answer": "Saffron"}
    publisher = {"id": identifier, "context": {"title": titles, "sentences": sentences},
                 "supporting_facts": {"title": [earlier, gold, gold], "sent_id": [0, 0, 2]},
                 "never_read": "PUBLISHER_UNRELATED_FIELD"}
    common = ("<chat>Select the passage that answers the question. Use earlier evidence to identify the right entity "
              "when it is available. Reply with A or B.\n\nQuestion: " + question + "\n\nEarlier passage:\n" +
              passages[0][:256])
    views = []
    for gold_order in (0, 1):
        a, b = (passages[1], passages[2]) if gold_order == 0 else (passages[2], passages[1])
        text = common + "\n\nPassage A:\n" + a[:256] + "\n\nPassage B:\n" + b[:256] + "\n\nChoice:<assistant>"
        views.append({"id": identifier, "cohort": cohort, "expected": gold_order, "ids": list(map(ord, text))})
    return case, publisher, views


def assets(root, *, duplicate=False, missing=False, drift=False, missing_mirror=False):
    root.mkdir(mode=0o700)
    tok = root / "tokenizer"
    tok.mkdir()
    tokenizer = write(tok / "tokenizer.json", {"fixture": "tokenizer"})
    config = write(tok / "tokenizer_config.json", {"fixture": "chat"})
    linked, pub_linked, views_linked = make_case("INVENTED-LINKED", "linked", truncate=True)
    unlinked, pub_unlinked, views_unlinked = make_case("INVENTED-UNLINKED", "unlinked")
    first, second = root / "native1.parquet", root / "native2.parquet"
    publisher = (write(first, [{"id": "NOT_IN_ARCHIVE", "context": None, "supporting_facts": None}, pub_linked]),
                 write(second, [] if missing else [pub_unlinked, *([pub_linked] if duplicate else [])]))
    cases = [linked, unlinked]
    retrieval = write(root / "retrieval.json", cases)
    assert all(" " in title for case in cases for title in case["titles"])
    case_manifest = [{"id": case["id"], "cohort": case["cohort"],
                      "titles": [sha256(title.lower().encode()).hexdigest() for title in case["titles"]]}
                     for case in cases]
    data = write(root / "data-manifest.json", {"protocol": ARCHIVE_STUDY, "retrieval_sha256": retrieval,
                 "source_sha256": list(publisher), "counts": {"linked": 1, "unlinked": 1}, "cases": case_manifest})
    inputs = [views_unlinked[1], views_linked[0], views_linked[1], views_unlinked[0]]
    if drift:
        inputs[0]["ids"] = [79, *inputs[0]["ids"][1:]]
    if missing_mirror:
        inputs.pop()
    inputs_hash = write(root / "inputs.json", {"retrieval": inputs, "pg19": []})
    view_manifest = [{"id": row["id"], "cohort": row["cohort"], "expected": row["expected"],
                      "tokens": len(row["ids"])} for row in inputs]
    manifest = write(root / "input-manifest.json", {"protocol": ARCHIVE_STUDY, "data_manifest_sha256": data,
                     "tokenizer_sha256": tokenizer, "inputs_sha256": inputs_hash, "retrieval": view_manifest})
    out = root / "out"
    out.mkdir(mode=0o700)
    args = SimpleNamespace(work=root, tokenizer_dir=tok, publisher_parquet=[first, second], out=out)
    return args, Pins(retrieval, manifest, data, inputs_hash, publisher, tokenizer, config), inputs


def fixture_tokenizer(path):
    assert json.loads((path / "tokenizer.json").read_bytes()) == {"fixture": "tokenizer"}
    assert json.loads((path / "tokenizer_config.json").read_bytes()) == {"fixture": "chat"}
    return CharacterTokenizer()


def run(args, pins):
    return qualify(args, pins=pins, per_cohort=1, tokenizer_loader=fixture_tokenizer, parquet_file=NativeShapeParquet)


def must_stop(args, pins, why, existing=()):
    try:
        run(args, pins)
    except (QualificationError, FileExistsError) as error:
        assert why in str(error), str(error)
    else:
        raise AssertionError("invalid signed input or unsafe destination released a bundle")
    assert sorted(p.name for p in args.out.iterdir()) == list(existing)


def fixture():
    with TemporaryDirectory(prefix="kam-hotpot-tag-fixture-") as tmp:
        root = Path(tmp)
        args, pins, inputs = assets(root / "valid")
        report = run(args, pins)
        bundle = args.out / BUNDLE
        private = bundle / MASK_FILE
        safe = bundle / SAFE_FILE
        assert all((p.stat().st_mode & 0o777) == mode for p, mode in ((bundle, 0o700), (private, 0o600), (safe, 0o600)))
        assert file_hash(private) == report["mask_sha256"]
        assert json.loads(safe.read_bytes())["source_sha256"]["publisher"] == list(pins.publisher)
        assert report["questions"] == 2 and report["presentations"] == 4
        assert report["by_cohort"]["all"]["by_role"]["gold"]["truncated_away_sentences"] == 1
        assert report["by_cohort"]["all"]["by_role"]["gold"]["fully_visible_sentences"] == 3
        assert report["by_cohort"]["linked"]["by_role"]["earlier"]["questions_with_both_orders_admitted"] == 1
        records = json.loads(private.read_bytes())
        assert set(records) == {"study", "records"} and records["study"] == STUDY
        for i, (record, source) in enumerate(zip(records["records"], inputs, strict=True)):
            assert set(record) == {"ordinal", "token_count", "token_sha256", "earlier", "gold"}
            words = source["ids"]
            assert record["ordinal"] == i and record["token_sha256"] == token_sha256(words)
            assert record["token_count"] == len(words)
            assert not set(record["earlier"]) & set(record["gold"])
            earlier = "".join(chr(words[pos]) for pos in record["earlier"])
            gold = "".join(chr(words[pos]) for pos in record["gold"])
            assert earlier.startswith("The register mentions ") and gold.startswith("The winning mark was Saffron.")
        assert all(word not in private.read_text() and word not in safe.read_text()
                   for word in ("INVENTED-", "PUBLISHER_", "Saffron", '"expected"', '"ids"'))
        saved = file_hash(private)
        must_stop(args, pins, "initially be empty", [BUNDLE])
        assert file_hash(private) == saved
        for name, requirement in (("duplicate", "repeated across publisher"), ("missing", "all authorized rows"),
                                  ("drift", "archived prompt reconstruction"), ("missing_mirror", "paired presentation")):
            wrong, wpins, _ = assets(root / name, **{name: True})
            must_stop(wrong, wpins, requirement)
        wrong, wpins, _ = assets(root / "wrong-pin")
        must_stop(wrong, replace(wpins, inputs="0" * 64), "SHA256 mismatch for archived inputs.json")
        wrong, wpins, _ = assets(root / "ordered-publisher")
        wrong.publisher_parquet.reverse()
        must_stop(wrong, wpins, "SHA256 mismatch for publisher Parquet")
        wrong, wpins, _ = assets(root / "blocked-lock")
        lock = wrong.out / ".evidence-token-tags.lock"
        lock.symlink_to(root / "absent")
        must_stop(wrong, wpins, "File exists", [lock.name])
        wrong, wpins, _ = assets(root / "unsafe-output")
        wrong.out.chmod(0o755)
        must_stop(wrong, wpins, "mode-0700")
    print("generated HotpotQA evidence census fixture passed")


if __name__ == "__main__":
    fixture()
