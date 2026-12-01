"""Repeat the public page audit and resolve redirects for known source titles."""
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from urllib.parse import unquote, urlencode
from urllib.request import Request, urlopen
import json

from qualify import article_title, audit, bytes_hash, check, hash_bytes, load_reservations
from verify_mediawiki import URL, lookup

CHUNK = 30


def chunks(values):
    remaining = iter(values)
    while batch := list(islice(remaining, CHUNK)):
        yield batch


def resolve_titles(titles):
    params = {"action": "query", "redirects": "1", "titles": "|".join(titles),
              "format": "json", "formatversion": "2"}
    request = Request(URL + "?" + urlencode(params), headers={
        "User-Agent": "KAM-VitaminC-Source-Audit/1.0 (read-only public title redirects)",
        "Accept": "application/json",
    })
    with urlopen(request, timeout=12) as response:
        check(response.geturl().split("?", 1)[0] == URL, "unexpected Wikipedia endpoint")
        payload = response.read(2**20 + 1)
    check(len(payload) <= 2**20, "Wikipedia metadata response exceeds cap")
    query = json.loads(payload)["query"]
    aliases = {}
    for key in ("normalized", "converted", "redirects"):
        aliases.update({entry["from"]: entry["to"] for entry in query.get(key, ())})
    pages = {p["title"]: p["pageid"] for p in query["pages"] if "pageid" in p}
    results = {}
    for original in titles:
        seen = set()
        title = original
        while title in aliases and title not in seen:
            seen.add(title)
            title = aliases[title]
        if title in pages:
            results[original] = pages[title]
    return results, hash_bytes(payload)


def capped_requests(values, fetch):
    found = {}
    attempts = []
    errors = Counter()
    for chunk in chunks(values):
        for chance in (0, 1):
            try:
                records, digest = fetch(chunk)
            except (OSError, ValueError, KeyError) as error:
                errors[type(error).__name__] += 1
            else:
                found.update(records)
                attempts.append({"matched": len(records), "sha256": digest, "attempt": chance + 1})
                break
        else:
            attempts.append({"matched": 0, "unresolved_batch": True})
    return found, attempts, dict(errors)


def main():
    root = Path(__file__).resolve().parent
    checkout = Path("/private/tmp/kam-dec01-public.qux912")
    report, roster = audit(root / "private", checkout)
    capacity_file = root / "receipts" / "capacity.json"
    check(report == json.loads(capacity_file.read_bytes()), "frozen source cap failed replay")
    lock = json.loads((root / "source-lock.json").read_text())
    reserved, _, _ = load_reservations(checkout, lock)
    reserved |= {article_title(unquote(title)) for title in reserved}

    revision_ids = sorted({int(row["revision"]) for rows in roster.values() for row in rows})
    official, page_receipts, page_errors = capped_requests(revision_ids, lookup)
    needs_redirect = {}
    for phase, rows in roster.items():
        for row in rows:
            rid = int(row["revision"])
            if rid in official and article_title(official[rid][1]) != article_title(row["page"]):
                needs_redirect[rid] = unquote(row["page"]).replace("_", " ").strip()
    redirects, alias_receipts, alias_errors = capped_requests(sorted(set(needs_redirect.values())), resolve_titles)

    figures = {}
    resolved_ids = defaultdict(Counter)
    for phase, rows in roster.items():
        count = Counter(dict.fromkeys((
            "selected", "resolved_revision", "unresolved_revision", "reserved_current_title",
            "original_title_matches", "official_redirect_verified", "official_title_resolves_to_different_page",
            "archive_title_redirect_unresolved", "distinct_public_pages", "public_page_repeats",
        ), 0))
        for row in rows:
            count["selected"] += 1
            rid = int(row["revision"])
            if rid not in official:
                count["unresolved_revision"] += 1
                continue
            page_id, title, _ = official[rid]
            count["resolved_revision"] += 1
            count["reserved_current_title"] += article_title(title) in reserved
            resolved_ids[phase][page_id] += 1
            if rid not in needs_redirect:
                count["original_title_matches"] += 1
            elif (alias := redirects.get(needs_redirect[rid])) is None:
                count["archive_title_redirect_unresolved"] += 1
            elif alias == page_id:
                count["official_redirect_verified"] += 1
            else:
                count["official_title_resolves_to_different_page"] += 1
        count["distinct_public_pages"] = len(resolved_ids[phase])
        count["public_page_repeats"] = sum(n - 1 for n in resolved_ids[phase].values())
        figures[phase] = dict(count)
    shared = len(resolved_ids["test"].keys() & resolved_ids["dev"].keys())
    valid = not shared and all(not any(metrics[field] for field in (
        "unresolved_revision", "reserved_current_title", "official_title_resolves_to_different_page",
        "archive_title_redirect_unresolved", "public_page_repeats",
    )) for metrics in figures.values())
    aggregate = {
        "capacity_sha256": hash_bytes(capacity_file.read_bytes()),
        "script_sha256": bytes_hash(root, Path(__file__).name),
        "readback_plan_sha256": bytes_hash(root, "PAGE-READBACK.md"),
        "counts": figures, "cross_phase_public_page_id_collisions": shared,
        "full_page_and_reservation_gate_passed": valid,
        "official_revision_batches": page_receipts, "official_redirect_batches": alias_receipts,
        "transport_error_counts": {"revision": page_errors, "redirect": alias_errors},
    }
    with (root / "receipts" / "official-page-readback.json").open("x") as output:
        json.dump(aggregate, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps({k: aggregate[k] for k in ("counts", "cross_phase_public_page_id_collisions",
          "full_page_and_reservation_gate_passed", "transport_error_counts")}, sort_keys=True))


if __name__ == "__main__":
    main()
