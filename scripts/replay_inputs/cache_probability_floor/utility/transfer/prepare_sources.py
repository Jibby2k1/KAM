"""Normalize audited public text for the frozen utility transfer."""
import csv
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source"))
from extract_text import END, START, book, normalize

BODY_SECTIONS = {"RULES", "PRORULES", "NOTICES", "NEWPART", "PRESDOC", "PRESDOCS"}
TEXT_BLOCKS = {"P", "HD", "FP", "LI", "SUBJECT"}
SKIP = {"PRTPAGE", "CNTNTS"}


def paragraphs(element):
    if element.tag in SKIP:
        return
    if element.tag in TEXT_BLOCKS and not any(x.tag in TEXT_BLOCKS for x in element.iter() if x is not element):
        text = "".join(element.itertext()).strip()
        if text:
            yield text
        return
    for child in element:
        yield from paragraphs(child)


def fr(path, ident):
    root = ET.parse(path).getroot()
    assert root.tag == "FEDREG"
    dates = {datetime.strptime(x.text.strip(), "%A, %B %d, %Y").date()
             for x in root.findall("DATE")}
    assert dates == {date.fromisoformat(ident)}, dates
    volume, number = (root.findtext(x).strip() for x in ("VOL", "NO"))
    blocks = [v for x in root if x.tag in BODY_SECTIONS for v in paragraphs(x)]
    assert len(blocks) >= 300
    return "\n\n".join(blocks), dict(volume=volume, number=number, paragraphs=len(blocks))


def book_text(path, expected_author, expected_title):
    raw = path.read_text(encoding="utf-8-sig")
    start, end = START.search(raw), END.search(raw)
    assert start and end and start.end() < end.start()
    header = raw[:start.start()]
    author = re.search(r"(?m)^Author:\s*(.+)$",header).group(1).strip()
    title = re.search(r"(?m)^Title:\s*(.+)$",header).group(1).strip()
    assert author == expected_author, (path, author)
    assert title in (expected_title, f"{expected_title}: A Story of San Francisco",
                     f"{expected_title}; Or, The Korl Woman"), (path, title)
    text, _ = book(raw)
    return text, dict(author=author,title=title)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prepare(root):
    clean = root / "clean"
    clean.mkdir(exist_ok=True, mode=0o700)
    entries = {}
    roster = root / "SOURCE_ROSTER.tsv"
    with roster.open(newline="") as stream:
        for kind, ident, *meta in csv.reader(stream,delimiter="\t"):
            name = f"{kind}-{ident}"
            assert name not in entries
            if kind == "book":
                path = root / "raw" / f"{name}.txt"
                text, extra = book_text(path, *meta)
            else:
                assert kind == "fr"
                path = root / "raw" / f"{name}.xml"
                text, extra = fr(path, ident)
            normalized = normalize(text)
            assert len(normalized) >= 75_000
            (clean / f"{name}.txt").write_bytes(normalized)
            entries[name] = dict(kind=kind, bytes=len(normalized), metadata=meta,
                  source_sha256=sha(path.read_bytes()), body_sha256=sha(normalized), **extra)
    assert len(entries) == 16 and len({x["author"] for x in entries.values() if "author" in x})==8
    (root / "clean-receipt.json").write_text(json.dumps(dict(
        documents=entries, roster=sha(roster.read_bytes())), indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
