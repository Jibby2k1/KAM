"""Qualify a disjoint MuSiQue trial from sealed exposure manifests."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split())


def content_id(text):
    return sha256(normalized(text).encode()).hexdigest()


def identities(row):
    return {("id", row["id"]), ("question", content_id(row["question"]))} | {
        ("support", content_id(p["paragraph_text"]))
        for p in row["paragraphs"] if p["is_supporting"]
    }


def member(archive, split):
    path = f"data/musique_ans_v1.0_{split}.jsonl"
    with archive.open(path) as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def select(rows, exposure, count, salt):
    accepted = []
    tally = Counter()
    ordered = sorted(rows, key=lambda r: sha256(f"{salt}:{r['id']}".encode()).digest())
    for row in ordered:
        relevant = sum(p["is_supporting"] for p in row["paragraphs"])
        if not row["answerable"] or relevant != 2 or len(row["paragraphs"]) <= relevant:
            tally["ineligible"] += 1
            continue
        if not row.get("answer"):
            tally["missing_answer"] += 1
            continue
        keys = identities(row)
        overlap = exposure.intersection(keys)
        if overlap:
            tally.update("overlap_" + label for label in sorted({key[0] for key in overlap}))
            continue
        accepted.append(row)
        exposure.update(keys)
        if len(accepted) == count:
            break
    tally["qualified"] = len(accepted)
    return accepted, dict(tally)


def pin(path):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    exposure = set()
    pins = []
    for record in args.reserve:
        pins.append(pin(record))
        manifest = json.loads(record.read_text())
        if manifest["body_digest"] != "nfkc-casefold-alnum-sha256-v1" or not manifest["rows"]:
            raise ValueError("incompatible or empty exposure manifest")
        for row in manifest["rows"]:
            exposure.add(("id", row["id"]))
            exposure.add(("question", content_id(row["question"])))
            if not all(re.fullmatch(r"[a-f0-9]{64}", d) for d in row["support_body_sha256"]):
                raise ValueError("invalid support identity")
            exposure.update(("support", digest) for digest in row["support_body_sha256"])
    original = len(exposure)
    with ZipFile(args.source) as archive:
        held, h = select(member(archive, "dev"), exposure, args.held, "kam-geometry-held-v1")
        development, d = select(member(archive, "train"), exposure, args.dev, "kam-geometry-dev-v1")
        fit, t = select(member(archive, "train"), exposure, args.fit, "kam-geometry-fit-v1")
    status = "qualified" if tuple(map(len, (held, development, fit))) == (
        args.held, args.dev, args.fit) else "insufficient_disjoint_rows"
    safe = {"status": status, "prior_identity_count": original,
            "source_sha256": pin(args.source), "reserve_manifest_sha256": sorted(pins),
            "role_counts": {"held": h, "development": d, "fit": t}}
    with (args.output / "qualification.safe.json").open("x") as out:
        json.dump(safe, out, sort_keys=True)
        out.write("\n")
    if status == "qualified":
        for name, role in (("held", held), ("development", development), ("fit", fit)):
            with (args.output / (name + ".private.json")).open("x") as out:
                json.dump({"rows": role}, out, ensure_ascii=False, separators=(",", ":"))
                out.write("\n")
    return 0 if status == "qualified" else 2


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--reserve", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for role, default in (("fit", 96), ("dev", 48), ("held", 128)):
        parser.add_argument("--" + role, default=default, type=int)
    wanted = parser.parse_args()
    if min(wanted.fit, wanted.dev, wanted.held) <= 0:
        parser.error("positive role sizes required")
    os.umask(0o077)
    if wanted.output.stat().st_mode & 0o077:
        parser.error("private output directory required")
    raise SystemExit(run(wanted))
