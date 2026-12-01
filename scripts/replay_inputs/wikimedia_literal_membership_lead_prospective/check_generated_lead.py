"""Test the prospective whole-page unheaded roster with generated strings only."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
PROSPECT_SHA256 = "6aacedc21523c1ebba02ffefff6574592bca8153ad27aefd6d3e957e0aa53690"
INTRO = re.compile(r"(?:'''([^\[\]{}<>&|:=]+?)'''|([^\[\]{}<>&|:=]+?)) may refer to:")
SUFFIX = " may refer to:"
DISALLOWED_CUE = "[]{}<>&|:="


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def qualified(alias, rows, strict):
    if not rows:
        raise strict.Unresolved("empty_lead")
    normalized = [row[3] for row in rows]
    if len(set(normalized)) != len(normalized):
        raise strict.Unresolved("duplicate_lead_title")
    return alias, tuple(rows)


def regex_lead(rows, strict):
    nonempty = [(i, value) for i, value in enumerate(rows) if value.strip()]
    if not nonempty:
        raise strict.Unresolved("no_lead")
    first_number, first = nonempty[0]
    opener = INTRO.fullmatch(first)
    if opener is None:
        raise strict.Unresolved("missing_explicit_lead_intro")
    group = 1 if opener[1] is not None else 2
    raw_cue = opener[group]
    if "''" in raw_cue:
        raise strict.Unresolved("unsupported_cue_format")
    alias = (first_number, opener.start(group), opener.end(group), strict.key(raw_cue))
    items = []
    metadata = False
    for i, line in nonempty[1:]:
        if line.lstrip().startswith("="):
            heading = strict.HEADING.fullmatch(line)
            if heading is None or strict.key(heading[1]).casefold() not in strict.EXCLUDED:
                raise strict.Unresolved("nonmetadata_heading")
            metadata = True
        elif not metadata:
            match = strict.LINK.fullmatch(line)
            if match is None:
                raise strict.Unresolved("unresolved_lead_line")
            items.append((i, match.start(1), match.end(1), strict.validate_link(*match.groups())))
    return qualified(alias, items, strict)


def state_lead(rows, strict):
    alias = None
    metadata = False
    items = []
    for i, line in enumerate(rows):
        if not line.strip():
            continue
        if alias is None:
            if not line.endswith(SUFFIX):
                raise strict.Unresolved("missing_explicit_lead_intro")
            raw = line[:-len(SUFFIX)]
            if raw.startswith("'''") and raw.endswith("'''"):
                start, end = 3, len(raw) - 3
            else:
                start, end = 0, len(raw)
            val = raw[start:end]
            if "''" in val or any(c in val for c in DISALLOWED_CUE):
                raise strict.Unresolved("unsupported_cue_format")
            alias = (i, start, end, strict.key(val))
        elif line.lstrip().startswith("="):
            name = strict.manual_heading(line)
            if name is None or name.casefold() not in strict.EXCLUDED:
                raise strict.Unresolved("nonmetadata_heading")
            metadata = True
        elif not metadata:
            items.append(strict.manual_link(line, i))
    if alias is None:
        raise strict.Unresolved("no_lead")
    return qualified(alias, items, strict)


def lead_result(old, new, strict):
    replies = []
    for body in old, new:
        normalized = []
        for parse in regex_lead, state_lead:
            try:
                normalized.append(parse(strict.prepared(body), strict))
            except strict.Unresolved:
                normalized.append(None)
        if normalized[0] != normalized[1]:
            return "parser_disagreement", None
        replies.append(normalized[0])
    if any(item is None for item in replies):
        return "unresolved_or_missing_positive_lead", None
    if replies[0][0][3] != replies[1][0][3]:
        return "unmatched_literal_cue", None
    left, right = [{r[3] for r in item[1]} for item in replies]
    if left == right:
        state = "unchanged"
    elif len(left) == 1 and len(right) == 2 and left < right:
        state = "exact_one_to_two"
    elif len(left) == 2 and len(right) == 1 and right < left:
        state = "exact_two_to_one"
    else:
        state = "other_change"
    return state, (len(right - left), len(left - right))


def fixture(strict):
    cue = "'''Imaginary Alloy''' may refer to:\n"
    a = "* [[Imaginary Amber]]\n"
    b = "* [[Imaginary_Beryl|plain display]], a generated example.\n"
    c = "* [[Imaginary Cobalt]]\n"
    other = "== See also ==\n* [[Imaginary Quartz]]\n"
    named = "== Fabricated named group ==\n"
    cases = (
        (cue + a, cue + a + b, "exact_one_to_two", (1, 0)),
        (cue + a + b, cue + a, "exact_two_to_one", (0, 1)),
        (cue + a + b + other, cue + a + b.replace("plain display", "edited wording"), "unchanged", (0, 0)),
        (cue + a + b, cue + a + c, "other_change", (1, 1)),
        (cue + a, cue.replace("Alloy", "Other Name") + a, "unmatched_literal_cue", None),
        (cue + a, cue + a + a, "unresolved_or_missing_positive_lead", None),
        (cue + a, cue + "* [[Imaginary Azure#Fragment]]\n", "unresolved_or_missing_positive_lead", None),
        (cue + a, cue, "unresolved_or_missing_positive_lead", None),
        (cue + a, cue + a + "{{ambiguous|anything}}", "unresolved_or_missing_positive_lead", None),
        (cue + a, cue + a + "<!-- prose -->\n", "unresolved_or_missing_positive_lead", None),
        (cue + a, cue + a + named + b, "unresolved_or_missing_positive_lead", None),
        (named + a, named + a + b, "unresolved_or_missing_positive_lead", None),
    )
    counts = Counter()
    outcomes = Counter()
    for old, new, expected_state, expected_absence in cases:
        strict_result = strict.paired_counts(old, new)
        strict_skip = bool(strict_result["no_shared_named_section_pairs"])
        state, absence = lead_result(old, new, strict)
        assert (state, absence) == (expected_state, expected_absence)
        outcomes[state] += 1
        counts["strict_no_shared_named_section_pairs"] += strict_skip
        counts["strict_named_section_pairs_with_qualifying_region"] += strict_result["pairs_with_qualified_section"]
        if absence is not None:
            counts["whole_page_lead_pairs_qualified"] += 1
            counts["strict_no_shared_pairs_positively_recovered"] += strict_skip
            counts["literal_additions"] += absence[0]
            counts["literal_removals"] += absence[1]
    assert counts["strict_no_shared_pairs_positively_recovered"] == counts["whole_page_lead_pairs_qualified"] == 4
    return {"generated_pairs": len(cases), "counts": dict(counts), "lead_outcomes": dict(outcomes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict-package", type=Path, default=HERE.parent / "wikimedia_literal_membership_development")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    prospect = HERE / "prospect.json"
    if digest(prospect) != PROSPECT_SHA256:
        raise SystemExit("Prospective lock differs.")
    plan = json.loads(prospect.read_bytes())
    original_path = args.strict_package / "literal_membership.py"
    if digest(original_path) != plan["prior_literal_source_sha256"]:
        raise SystemExit("Exact prior strict parser differs.")
    sys.path.insert(0, str(args.strict_package.resolve()))
    import literal_membership as strict
    report = {
        "study": plan["study"],
        "prospect_sha256": PROSPECT_SHA256,
        "runner_sha256": digest(Path(__file__)),
        "prior_strict_aggregate_sha256": plan["prior_strict_aggregate_sha256"],
        "scope": "Constructed fixtures only. No natural rows or source requests.",
        "network_requests": 0,
        **fixture(strict),
    }
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
