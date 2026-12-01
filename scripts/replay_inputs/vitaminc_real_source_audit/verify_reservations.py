"""Check public page identity for every selected, already frozen VitaminC source."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import sleep
from urllib.parse import unquote
import json

from qualify import article_title, audit, bytes_hash, check, hash_bytes, load_reservations
from verify_mediawiki import lookup


def verify(release_dir, repo, capacity_file):
    local, chosen = audit(release_dir, repo)
    check(local == json.loads(capacity_file.read_bytes()), "sealed source cap cannot be reproduced")
    check([len(chosen[phase]) for phase in ("test", "dev")] == [512, 64], "sealed panel has unexpected capacity")
    lock = json.loads(Path(__file__).with_name("source-lock.json").read_text())
    prior_titles, _, _ = load_reservations(repo, lock)
    expanded_prior_titles = {article_title(unquote(raw)) for raw in prior_titles}
    revision_ids = sorted({int(row["revision"]) for rows in chosen.values() for row in rows})
    check(len(revision_ids) == 576, "sealed panel contains repeated author revision IDs")

    public_records = {}
    response_digests = []
    failures = 0
    for start in range(0, len(revision_ids), 50):
        try:
            found, digest = lookup(revision_ids[start:start + 50])
        except (OSError, ValueError, KeyError):
            failures += 1
        else:
            public_records.update(found)
            response_digests.append(digest)
        sleep(0.2)

    by_phase = {}
    page_ids = defaultdict(Counter)
    for phase, rows in chosen.items():
        counts = Counter(dict.fromkeys((
            "public_revision_unresolved", "original_archive_title_matches_current",
            "url_decoding_additional_title_match", "unresolved_title_difference",
            "current_title_matches_existing_reservation",
        ), 0))
        for row in rows:
            record = public_records.get(int(row["revision"]))
            if record is None:
                counts["public_revision_unresolved"] += 1
                continue
            page, title, _ = record
            page_ids[phase][page] += 1
            current = article_title(title)
            if current == article_title(row["page"]):
                counts["original_archive_title_matches_current"] += 1
            elif current == article_title(unquote(row["page"])):
                counts["url_decoding_additional_title_match"] += 1
            else:
                counts["unresolved_title_difference"] += 1
            if current in prior_titles or article_title(unquote(title)) in expanded_prior_titles:
                counts["current_title_matches_existing_reservation"] += 1
        counts["selected_components"] = len(rows)
        counts["public_distinct_resolved_pages"] = len(page_ids[phase])
        counts["multiple_selections_on_a_public_page"] = sum(n - 1 for n in page_ids[phase].values())
        by_phase[phase] = dict(counts)
    return {
        "official_public_revision_batches_attempted": (len(revision_ids) + 49) // 50,
        "official_public_revision_batches_failed": failures,
        "public_metadata_response_sha256_in_request_order": response_digests,
        "cross_phase_public_page_id_collisions": len(page_ids["test"].keys() & page_ids["dev"].keys()),
        "by_phase": by_phase,
        "commitments": {
            "plan_sha256": bytes_hash(Path(__file__).parent, "RESERVATION-CHECK.md"),
            "capacity_sha256": hash_bytes(capacity_file.read_bytes()),
            "audit_script_sha256": bytes_hash(Path(__file__).parent, Path(__file__).name),
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--reservation-checkout", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.release_dir, args.reservation_checkout, args.capacity)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
