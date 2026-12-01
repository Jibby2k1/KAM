"""Freeze previously qualified source identities without exporting source text."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urlsplit
from unicodedata import normalize
import json
import sys

ROOT = Path(__file__).resolve().parent
E146 = Path("/private/tmp/kam-dec01/vitaminc_native_capacity/public-e146")
ARCHIVES = E146.parent / "private"
RESERVATIONS = Path("/private/tmp/kam-dec01-public.qux912")
sys.path.insert(0, str(E146))
from qualify import audit, check, folded, parse_phase, priority

EXPECTED_FOLLOW_UP = "361a9d8a8a1ba83dc5bfce58897b6d593b5eea74652aa45bd109fea3e6994384"
EXPECTED_CAPACITY = "62816dac202369c7d85631ebbc6b9f318e33d408ad09505615ec7e51ddc14a34"


def digest(payload):
    return sha256(payload).hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def content_hash(path):
    return digest(path.read_bytes())


def lookup_title(raw):
    if raw.startswith(("https://", "http://")):
        url = urlsplit(raw)
        check(url.hostname == "en.wikipedia.org" and url.path.startswith("/wiki/"),
              "a source title URL is outside the locked namespace")
        raw = unquote(url.path.removeprefix("/wiki/"))
    return normalize("NFC", raw.replace("_", " ").strip())


def tag(kind, text):
    return digest((kind + "\0" + text).encode())


def make_inventory():
    check(content_hash(ROOT / "FOLLOW_UP.md") == EXPECTED_FOLLOW_UP, "follow-up commitment changed")
    e146_capacity = E146 / "receipts" / "capacity.json"
    check(content_hash(e146_capacity) == EXPECTED_CAPACITY, "prior capacity commitment changed")
    aggregate, _ = audit(ARCHIVES, RESERVATIONS)
    check(aggregate == json.loads(e146_capacity.read_bytes()), "prior capacity cannot be reproduced")
    source = json.loads((E146 / "source-lock.json").read_bytes())
    reserve = set()
    for rel, expected in source["reservation_source_sha256"].items():
        path = RESERVATIONS / rel
        check(content_hash(path) == expected, "prior reservation input changed")
        if path.name == "geometry-pilot.json":
            raw_titles = [r["endpoint_title"] for r in json.loads(path.read_bytes())["pilot_reservations"]]
        else:
            raw_titles = path.read_text().splitlines()
        reserve.update(t for raw in raw_titles if (t := lookup_title(raw)))
    rows = []
    for phase in ("test", "dev"):
        accepted, _ = parse_phase(ARCHIVES, phase, {})
        for row in accepted:
            title = lookup_title(row["page"])
            key = priority(phase, "\0".join((row["revision"], row["case"], row["claim"])))
            rows.append({
                "phase": phase, "author_revision": int(row["revision"]), "archive_title": title,
                "row_choice_sha256": key, "direction": row["direction"],
                "duplicate_keys": sorted({
                    tag("claim", folded(row["claim"])),
                    *(tag("evidence", folded(text)) for text in row["texts"]),
                }),
            })
    check(len(rows) == len({row["row_choice_sha256"] for row in rows}) == 18139, "prior source pairing mismatch")
    revisions = sorted({row["author_revision"] for row in rows})
    archive_titles = sorted({row["archive_title"] for row in rows})
    check(len(revisions) == 7708, "unexpected qualified revision-key count")
    invalid_titles = [t for t in set(archive_titles) | reserve if "|" in t or any(ord(c) < 32 for c in t)]
    check(not invalid_titles, "some source titles cannot enter the fixed MediaWiki request encoding")
    objects = {
        "candidate_rows": sorted(rows, key=lambda row: row["row_choice_sha256"]),
        "reserved_title_requests": sorted(reserve),
        "candidate_title_requests": archive_titles,
        "candidate_revision_requests": revisions,
    }
    output = ROOT / "private" / "inventory.json"
    with output.open("xb") as stream:
        stream.write(encoded(objects))
    receipt = {
        "E146_capacity_sha256": EXPECTED_CAPACITY,
        "follow_up_sha256": EXPECTED_FOLLOW_UP,
        "inventory_sha256": content_hash(output),
        "inventory_script_sha256": content_hash(Path(__file__)),
        "candidate_dyads": dict(Counter(row["phase"] for row in rows)),
        "candidate_revision_requests": len(revisions),
        "candidate_title_requests": len(archive_titles),
        "reserved_title_requests": len(reserve),
        "deduplicated_title_requests": len(set(archive_titles) | reserve),
        "reusable_exact_cache_entries_at_freeze": 0,
    }
    with (ROOT / "receipts" / "inventory.json").open("xb") as stream:
        stream.write(encoded(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    make_inventory()
