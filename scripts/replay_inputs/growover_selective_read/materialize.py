"""Reconstruct the frozen ordered roster from the official GrowOVER archive."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def evidence(text):
    return normalize(" ".join(text) if isinstance(text, list) else text)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    with args.archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != lock["archive"]:
            raise ValueError("unexpected archive digest")
    allowed = {digest for split in lock["record_hashes"].values() for digest in split}
    records = {}
    with ZipFile(args.archive) as archive:
        for month in range(9, 13):
            with archive.open(f"growover_qa/{month:02}/qa.jsonl") as input_file:
                for line in input_file:
                    for article, values in json.loads(line).items():
                        for row in values or ():
                            if row["type"] != "CHANGED":
                                continue
                            record = [str(article), *(normalize(row.get(k)) for k in
                                      ("question", "old_answer", "answer")),
                                      evidence(row.get("old_text")), evidence(row.get("grounded_text"))]
                            digest = hashlib.sha256(canonical_json(record)).hexdigest()
                            if digest in allowed:
                                records[digest] = record
    roster = {split: [records[digest] for digest in digests]
              for split, digests in lock["record_hashes"].items()}
    output = canonical_json(roster) + b"\n"
    if hashlib.sha256(output).hexdigest() != lock["roster"]:
        raise ValueError("reconstructed ordered roster digest mismatch")
    args.output.write_bytes(output)


if __name__ == "__main__":
    main()
