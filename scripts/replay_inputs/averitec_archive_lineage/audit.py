"""Development-only audit of potential provenance contrasts in AVeriTeC."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).parent
INPUT = ROOT / "raw" / "train.json"
REVISION = "7c62d1ec8df3fb560d6efe2b85fa191135636f81"


def source(url):
    if not url:
        return None
    parsed = urlsplit(url)
    if parsed.hostname == "web.archive.org":
        wrapped = re.match(r"/web/[0-9]+[a-z_]*(?:/)(https?://.+)", parsed.path)
        if not wrapped:
            return None
        parsed = urlsplit(wrapped.group(1) + ("?" + parsed.query if parsed.query else ""))
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username:
        return None
    host = parsed.hostname.removeprefix("www.").lower()
    path = parsed.path.rstrip("/")
    return host, path, parsed.query


def inspect(data):
    totals = Counter()
    for row in data:
        totals["claims"] += 1
        prior = set()
        multiple_hosts = False
        for question in row["questions"]:
            totals["questions"] += 1
            valid = [key for a in question["answers"] if (key:=source(a.get("source_url")))]
            unique = set(valid)
            hosts = {k[0] for k in unique}
            totals["questions_with_source"] += bool(unique)
            totals["questions_with_repeated_locator"] += len(valid) > len(unique)
            totals["questions_with_multiple_urls"] += len(unique) >= 2
            totals["questions_with_multiple_hosts"] += len(hosts) >= 2
            multiple_hosts |= len(hosts) >= 2
            if unique & prior:
                totals["cross_question_locator_reuse"] += 1
            prior.update(unique)
        totals["claims_with_multihost_question"] += multiple_hosts
        totals["claims_with_multiple_locators"] += len(prior)>=2
        totals["claims_with_multiple_hosts"] += len({k[0] for k in prior})>=2
        totals["claims_with_original_url"] += source(row.get("original_claim_url")) is not None
    return dict(totals)


if __name__=="__main__":
    payload = INPUT.read_bytes()
    output = dict(split="publisher train only", revision=REVISION, sha256=sha256(payload).hexdigest(),
                  counts=inspect(json.loads(payload)), interpretation="Hostname is a locator proxy, not an editorial or upstream lineage label.")
    print(json.dumps(output, indent=2, sort_keys=True))
