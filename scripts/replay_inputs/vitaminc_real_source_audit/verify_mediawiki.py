"""Verify a fixed, small sample against public Wikipedia revision metadata."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

from qualify import article_title, audit, bytes_hash, check, hash_bytes, priority

URL = "https://en.wikipedia.org/w/api.php"
SAMPLE_SIZE = 6


def lookup(revisions):
    params = {
        "action": "query",
        "prop": "revisions",
        "revids": "|".join(map(str, sorted(revisions))),
        "rvprop": "ids|timestamp",
        "format": "json",
        "formatversion": "2",
    }
    request = Request(URL + "?" + urlencode(params), headers={
        "User-Agent": "KAM-VitaminC-Source-Audit/1.0 (read-only public revision identifiers)",
        "Accept": "application/json",
    })
    with urlopen(request, timeout=20) as response:
        check(response.geturl().split("?", 1)[0] == URL, "unexpected public revision endpoint")
        raw = response.read(2**20 + 1)
    check(len(raw) <= 2**20, "metadata response exceeds cap")
    data = json.loads(raw)
    check("query" in data, "expected Wikipedia query response missing")
    by_id = {}
    for page in data["query"].get("pages", []):
        for revision in page.get("revisions", []):
            by_id[revision["revid"]] = (page["pageid"], page["title"], revision)
    return by_id, hash_bytes(raw)


def audit_sample(release_dir, repo, capacity_file):
    local, chosen = audit(release_dir, repo)
    check(local == json.loads(capacity_file.read_bytes()), "sealed source cap cannot be reproduced")
    sample = {}
    for phase in ("test", "dev"):
        check(len(chosen[phase]) >= SAMPLE_SIZE, "no registered source sample")
        rank = lambda row: priority("mediawiki/" + phase, row["component"])
        sample[phase] = sorted(chosen[phase], key=rank)[:SAMPLE_SIZE]
    revision_ids = {int(row["revision"]) for group in sample.values() for row in group}
    current, current_digest = lookup(revision_ids)
    parent_set = {entry[2]["parentid"] for entry in current.values() if entry[2]["parentid"] > 0}
    parents, parent_digest = lookup(parent_set)
    result = {}
    for phase, selected in sample.items():
        counts = Counter()
        for row in selected:
            rev = current.get(int(row["revision"]))
            if rev is None:
                continue
            counts["public_revision_resolved"] += 1
            page_id, title, meta = rev
            if article_title(title) == article_title(row["page"]):
                counts["author_article_title_matches_public_title"] += 1
            parent = parents.get(meta["parentid"])
            if parent is None:
                continue
            counts["public_parent_resolved"] += 1
            parent_page, _, parent_meta = parent
            if page_id == parent_page and parent_meta["timestamp"] < meta["timestamp"]:
                counts["parent_same_article_strictly_earlier"] += 1
        counts["sampled_components"] = len(selected)
        result[phase] = dict(counts)
    return {
        "method": "Deterministic six-per-phase current and parent revision metadata check",
        "public_metadata_response_sha256": {"edits": current_digest, "parents": parent_digest},
        "source_capacity_sha256": hash_bytes(capacity_file.read_bytes()),
        "script_sha256": bytes_hash(Path(__file__).parent, Path(__file__).name),
        "by_phase": result,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--reservation-checkout", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit_sample(args.release_dir, args.reservation_checkout, args.capacity)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit("Public metadata verification failed with " + type(error).__name__) from None
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
