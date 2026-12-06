"""Prepare or score the prespecified FOMC transfer without fitting on it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfile

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer

from capture_span import attach, load
from filter import predict
from prepare import TARGETS, TOKENIZER, norm, sha, tape, tokenize, write

FIT = "90014c43d3519c8279861fd209d387b092f3e63d82d0b23aeabf1e78dae67dab"
PROTOCOL = "0bb8cc71feb3743573448e8dc61e483af2f375e06fa6c422a737e4d726c055bb"
CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
YEARS = ("2024", "2025")


def paragraphs(path):
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    article = soup.find(id="article")
    if article is None or "Minutes of the Federal Open Market Committee" not in article.get_text(" ", strip=True):
        raise ValueError(f"could not identify the minutes in {path.name}")
    for element in article.select("script, style, sup"):
        element.decompose()
    return [" ".join(p.get_text(" ", strip=True).split())
            for p in article.find_all("p") if p.get_text(strip=True)]


def window_hashes(token_ids):
    return {hashlib.sha256(token_ids[i:i+129].tobytes()).hexdigest()
            for i in range(len(token_ids)-128)}


def build(root, primary, previous, cross, older):
    tokenizer = previous / "model/tokenizer.json"
    if sha(tokenizer) != TOKENIZER:
        raise ValueError("tokenizer differs from the original experiment")
    tok = Tokenizer.from_file(str(tokenizer))
    calendar = root / "raw/calendar.htm"
    meetings = sorted(set(re.findall(r'fomcminutes202[45][0-9]{4}\.htm', calendar.read_text())))
    historic = sorted(older.glob("fomcminutes*.htm"))
    if len(meetings) != 16 or any(sum(year in name for name in meetings) != 8 for year in YEARS):
        raise ValueError("unexpected calendar membership")
    if len(historic) != 16 or any(int(p.name[11:15]) >= 2024 for p in historic):
        raise ValueError("expected sixteen earlier FOMC minutes")
    prior_paragraphs = set()
    seen = set()
    for path in historic:
        lines = paragraphs(path)
        prior_paragraphs.update(map(norm, lines))
        seen.update(window_hashes(tokenize(tok, "\n".join(lines))))
    for folder in (primary, previous, cross):
        receipt = json.loads((folder / "source-receipt.json").read_text())
        for name, record in receipt["sources"].items():
            path = folder / f"{name}.npz"
            if sha(path) != record["sha256"]:
                raise ValueError(f"prior tape changed: {path}")
            seen.update(hashlib.sha256(row.tobytes()).hexdigest() for row in load(path)["windows"])
    receipt = json.loads((previous / "source-receipt.json").read_text())
    counts = previous / "count-train.npz"
    if sha(counts) != receipt["count_sha256"]:
        raise ValueError("prior count tape changed")
    count = load(counts)
    for ids in np.split(count["ids"], count["ends"][:-1]):
        seen.update(window_hashes(ids))

    docs = {name: paragraphs(root / "raw" / name) for name in meetings}
    multiplicity = Counter(norm(p) for lines in docs.values() for p in lines)
    source = {"calendar": CALENDAR, "calendar_sha256": sha(calendar),
              "older_minutes": {p.name: sha(p) for p in historic}, "sources": {}}
    for year in YEARS:
        names = [name for name in meetings if year in name]
        kept = {name: [p for p in docs[name] if norm(p) not in prior_paragraphs and multiplicity[norm(p)] == 1]
                for name in names}
        joined = {name: "\n".join(kept[name]) for name in names}
        data, fixtures, overlap = tape(joined, tok, count["delimiters"], seen, 12)
        second, checks = attach(data, joined, tok)
        path = root / f"{year}.npz"
        aux = root / f"{year}-second.npz"
        np.savez_compressed(path, **data)
        np.savez_compressed(aux, second=second)
        source["sources"][year] = {
            "sha256": sha(path), "successor_sha256": sha(aux), "targets": len(data["windows"]) * TARGETS,
            "meetings": {name: sha(root / "raw" / name) for name in names},
            "excluded_paragraphs": sum(len(docs[name]) - len(kept[name]) for name in names),
            "future_brute_fixtures": fixtures, "exact_overlap_exclusions": overlap, **checks,
        }
    write(root / "source-receipt.json", source)


def lock_or_score(root, primary, previous, mode):
    source_fit = primary / "fit-seal.json"
    if sha(source_fit) != FIT or sha(root / "REPLICATION.md") != PROTOCOL:
        raise ValueError("registered replication or inherited fit changed")
    fit = json.loads(source_fit.read_text())
    fit.update(sources=sha(root / "source-receipt.json"), inherited_fit_seal=FIT, replication_protocol=PROTOCOL)
    if mode == "prepare":
        copyfile(primary / "PROTOCOL.md", root / "PROTOCOL.md")
        write(root / "fit-seal.json", fit)
    else:
        if json.loads((root / "fit-seal.json").read_text()) != fit:
            raise ValueError("replication differs from the frozen fit")
        predict(root, previous, YEARS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    for name in ("root", "primary", "previous", "cross", "older"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        build(args.root, args.primary, args.previous, args.cross, args.older)
    lock_or_score(args.root, args.primary, args.previous, args.mode)
