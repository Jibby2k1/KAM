#!/usr/bin/env python3
"""Screen fresh Philadelphia Fed series for independent revision episodes."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import SERIES as EARLIER_SERIES, read_series

PROTOCOL = "kam-ld12-fed-transfer-eligibility-v1"
FIRST_YEAR = 2013
LAST_YEAR = 2025
MAX_LAG = 4


def audit(work, downloads, output):
    snapshot = read(downloads)
    panels, exclusions = {}, {}
    assert set(snapshot["found"]).isdisjoint(EARLIER_SERIES)
    for series, pin in sorted(snapshot["found"].items()):
        path = work / pin["file"]
        assert digest(path) == pin["sha256"]
        try:
            timeline = read_series(path, series)
        except (AssertionError, BadZipFile, KeyError, TypeError, ValueError):
            exclusions[series] = "quarterly observations/vintages parser contract not met"
            continue
        observations = Counter()
        changes = Counter()
        quarterly_blocks = set()
        latest_vintage = max(v for releases in timeline.values() for v in releases)
        for observation, releases in timeline.items():
            year = observation // 4
            if not FIRST_YEAR <= year <= LAST_YEAR or observation + MAX_LAG > latest_vintage:
                continue
            early = [(v, value) for v, value in sorted(releases.items())
                     if observation < v <= observation + MAX_LAG]
            count = sum(earlier[1] != later[1] for earlier, later in zip(early, early[1:]))
            if count:
                observations[year] += 1
                changes[year] += count
                quarterly_blocks.add(observation)
        panels[series] = {
            "source": pin, "eligible_addresses": sum(observations.values()),
            "by_observation_year": dict(observations), "candidate_changes": sum(changes.values()),
            "latest_vintage_quarter_index": latest_vintage, "observation_blocks": sorted(quarterly_blocks),
        }
    all_blocks = {q for p in panels.values() for q in p["observation_blocks"]}
    assert panels and all_blocks
    write_json(output, {
        "protocol": PROTOCOL, "script_sha256": digest(Path(__file__)),
        "workbook_reader_sha256": digest(Path(__file__).with_name("prepare_kam_vintage_revisions.py")),
        "downloads_manifest_sha256": digest(downloads), "year_range_inclusive": [FIRST_YEAR, LAST_YEAR],
        "latest_eligible_release_after_observation_quarters": MAX_LAG,
        "excluded_existing_series": sorted(EARLIER_SERIES), "unusable_format": exclusions,
        "unavailable_download": snapshot["download_failures"],
        "series": panels, "total_eligible_addresses": sum(p["eligible_addresses"] for p in panels.values()),
        "observation_blocks": len(all_blocks), "role": "source eligibility only, before test freeze and modeling",
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    audit(args.work, args.work / "downloads.json", args.output)
