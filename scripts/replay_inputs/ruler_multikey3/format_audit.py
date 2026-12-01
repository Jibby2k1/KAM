"""Audit exact UUID extraction from previously sealed E154 outputs."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

from grade_local import check, gather_truth, spec, validate_generation, verify_author_scoring, write
from materialize import UUIDV4, normalized_score_api


ENTITY = re.compile(r"(?<![A-Za-z0-9])" + UUIDV4 + r"(?![A-Za-z0-9])", re.IGNORECASE)


def parse(response):
    matches = [m for m in ENTITY.finditer(response)]
    distinct = {m.group().lower() for m in matches}
    outside = ENTITY.sub("", response)
    return {
        "unique": next(iter(distinct)) if len(distinct) == 1 else None,
        "occurrences": len(matches), "distinct": len(distinct),
        "wrapped_with_other_text": bool(matches) and bool(outside.strip()),
        "wrapped_with_alphabetic_text": bool(matches) and any(ch.isalpha() for ch in outside),
        "has_uppercase_uuid": any(m.group().lower() != m.group() for m in matches),
    }


def inspect(args):
    execution, protocol, admission = spec()
    verify_author_scoring(args.upstream)
    raw, _, _ = validate_generation(args.run, args.expected_score_seal, execution, protocol, admission)
    postprocess, _ = normalized_score_api(args.upstream)
    parsed = {}
    for w in map(str, execution["widths"]):
        parsed[w] = {name: [(r["id"], parse(postprocess(r["completion"], {})))
                             for r in model["by_width"][w]["rows"]]
                     for name, model in raw.items()}
    results = {}
    for w, by_arm in parsed.items():
        n = protocol["panels"][f"test-{w}"]["num_samples"]
        truth = gather_truth(args.truth, w, admission, n)
        by_name = {}
        for name, data in by_arm.items():
            count = Counter()
            for (ident, r), gold in zip(data, truth, strict=True):
                check(gold["id"] == ident, "Changed item ordering")
                unique = r["unique"]
                count["single_distinct"] += r["distinct"] == 1
                count["multiple_distinct"] += r["distinct"] > 1
                count["no_uuid"] += r["distinct"] == 0
                count["same_uuid_repeated"] += r["distinct"] == 1 and r["occurrences"] > 1
                count["wrapped_with_other_text"] += r["wrapped_with_other_text"]
                count["wrapped_with_alphabetic_text"] += r["wrapped_with_alphabetic_text"]
                count["has_uppercase_uuid"] += r["has_uppercase_uuid"]
                count["unique_return_matches_gold"] += unique == gold["outputs"][0].lower()
            by_name[name] = dict(count, rows=n)
        results[w] = by_name
    write(args.output, {"study": "E154 sealed-output sensitivity", "widths": results,
        "all_extractions_frozen_before_opening_truth": True,
        "ambiguous_or_absent_outputs_abstain": True,
        "normalized_case": True, "original_benchmark_grade_preserved": True,
        "score_seal_sha256": args.expected_score_seal})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("run", "truth", "upstream", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--expected-score-seal", required=True)
    inspect(p.parse_args())
