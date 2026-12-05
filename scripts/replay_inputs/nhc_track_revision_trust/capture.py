"""Hash-select complete storm deck pairs from publisher indexes, then pin the bytes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

BASE = "https://ftp.nhc.noaa.gov/atcf/archive"
SEASONS = range(2019, 2026)
COUNTS = {"al": 9, "ep": 9}
FILE_MAX = 25_000_000


def fetch(url, limit):
    with urlopen(Request(url, headers={"User-Agent": "KAM provenance research"}), timeout=22) as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Size limit exceeded for {url}")
    return data


def roster(year, root):
    url = f"{BASE}/{year}"
    data = fetch(url + "/", 600_000)
    (root / f"catalog-{year}.html").write_bytes(data)
    names = set(re.findall(r'href="([ab](?:al|ep)\d{6}\.dat\.gz)"', data.decode(), flags=re.I))
    candidates = [k[1:] for k in names if k.startswith("a") and "b" + k[1:] in names]
    return sorted({str(year) + "/" + tag
                   for basin, count in COUNTS.items()
                   for tag in sorted((tag for tag in candidates if tag.startswith(basin)),
                                     key=lambda x: sha256(f"KAM-NHC-natural-20261205:{x}".encode()).digest())[:count]})


def deck(root, tag):
    _, stub = tag.split("/")
    outcome = {}
    for prefix in "ab":
        name = prefix + stub
        target = root / name
        # This directory contains only this frozen roster; retained files resume interrupted transfers.
        if not target.exists():
            body = fetch(f"{BASE}/{tag[:4]}/{name}", FILE_MAX)
            if not body.startswith(b"\x1f\x8b"):
                raise ValueError(name)
            target.write_bytes(body)
        data = target.read_bytes()
        outcome[name] = {"bytes": len(data), "sha256": sha256(data).hexdigest(), "url": f"{BASE}/{tag[:4]}/{name}"}
    return outcome


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        source_roster = root / "roster.json"
        if source_roster.exists():
            tags = json.loads(source_roster.read_bytes())
        else:
            tags = sorted(t for group in pool.map(lambda y: roster(y, root), SEASONS) for t in group)
            assert len(tags) == len(SEASONS) * sum(COUNTS.values())
            source_roster.write_text(json.dumps(tags, indent=2) + "\n")
        rows = {f: v for result in pool.map(lambda tag: deck(root, tag), tags) for f, v in result.items()}
    (root / "sources.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
