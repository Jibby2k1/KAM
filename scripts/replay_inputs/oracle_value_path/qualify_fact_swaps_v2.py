"""Expand the prospective fact grammar without changing the v1 source or overlap checks."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json

import qualify_fact_swaps as registered

STUDY = "kam-2wiki-bridge-fact-swap-v2"
V1_STUDY = registered.STUDY
V1_FIRST = frozenset(registered.FIRST)
V1_SECOND = frozenset(registered.SECOND)
FIRST = {
    "father": r"\b(?:father was|father is|father named)\s*$",
    "mother": r"\b(?:mother was|mother is|mother named)\s*$",
    "spouse": r"\b(?:married(?: to)?|(?:spouse|wife|husband) (?:was|is))\s*$",
    "child": r"\b(?:son|daughter|child) (?:was|is|named)\s*$",
    "performer": r"\bperformed by\s*$",
    "creator": r"\bcreated by\s*$",
    "developer": r"\bdeveloped by\s*$",
    "manufacturer": r"\b(?:manufactured|produced) by\s*$",
}
TERMINAL = {
    "cause of death": (r"\b(?:died (?:of|from)|was killed by)\s*$",
                       r"\bcause of death\b|\b(?:what|how)\b.*\b(?:die|died|death)\b"),
    "place of burial": (r"\b(?:buried|interred) (?:in|at)\s*$",
                         r"\b(?:burial place|place of burial)\b|\bwhere\b.*\b(?:buried|interred)\b"),
    "educated at": (r"\b(?:educated at|graduated from|studied at)\s*$",
                    r"\b(?:education|educated|studied|graduated|university|school)\b"),
    "employer": (r"\b(?:employed by|worked for)\s*$",
                 r"\bemployer\b|\b(?:whom|who|where)\b.*\b(?:work|worked|employed)\b"),
    "award received": (r"\b(?:won|received|was awarded)\s*(?:the\s+)?$",
                       r"\b(?:award|prize|honour|honor)\b"),
    "country of citizenship": (r"\b(?:citizen|citizenship) (?:of|in)\s*$",
                               r"\b(?:citizen|citizenship)\b"),
    "father": (r"\bfather (?:was|is|named)\s*$", r"\bfather\b"),
    "mother": (r"\bmother (?:was|is|named)\s*$", r"\bmother\b"),
    "spouse": (r"\b(?:married(?: to)?|(?:spouse|wife|husband) (?:was|is))\s*$",
               r"\b(?:married|wife|husband|spouse)\b"),
    "child": (r"\b(?:son|daughter|child) (?:was|is|named)\s*$",
              r"\b(?:son|daughter|child)\b"),
    "country": (r"\b(?:located|situated) (?:in|within)\s*$", r"\bcountry\b"),
    "founded by": (r"\bfounded by\s*$", r"\b(?:founded|founder)\b"),
    "inception": (r"\b(?:established|founded|formed) (?:in|on)\s*$",
                  r"\b(?:inception|foundation)\b|\bwhen\b.*\b(?:founded|formed|established)\b"),
}

select = registered.qualify


def old_role(family):
    value = sha256(f"{V1_STUDY}:role:{family}".encode()).hexdigest()
    bucket = int(value[:8], 16) % 100
    return registered.ROLES[0 if bucket < 50 else 1 if bucket < 70 else 2]


def old_relation(row):
    evidence = row["evidences"]
    if isinstance(evidence, str):
        evidence = json.loads(evidence)
    if (row["type"] != "compositional" or len(evidence) != 2
            or any(len(fact) != 3 for fact in evidence)):
        return False
    return (registered.normal(evidence[0][1]) in V1_FIRST
            and registered.normal(evidence[1][1]) in V1_SECOND)


def census(candidates, exposed, blocked):
    roles = {role: Counter() for role in registered.ROLES}
    for family, options in candidates.items():
        row = roles[old_role(family)]
        row["literal_families"] += 1
        if family in blocked:
            row["previous_oracle_family"] += 1
            continue
        remaining = sum(not exposed.rejection(registered.row_identity(option)) for option in options)
        label = ("zero_remaining" if remaining == 0 else "one_remaining"
                 if remaining == 1 else "at_least_two_remaining")
        row[label] += 1
        row["unreserved_candidate_chains"] += remaining
    return {role: dict(sums) for role, sums in roles.items()}


def qualify_and_audit(rows, encode, exposure, wanted, min_families, blocked):
    source = defaultdict(list)
    frozen = []

    def tracked():
        for row in rows:
            if old_relation(row):
                chain = registered.candidate(row)
                if chain is not None:
                    source[chain.family].append(chain)
            yield row
        # This happens after exposure expansion from the complete source pass
        # and before any new pair changes the prior-document inventory.
        frozen.append(deepcopy(exposure))

    cohorts, safe = select(tracked(), encode, exposure, wanted, min_families, blocked)
    safe["v1_family_census"] = census(source, frozen[0], blocked)
    return cohorts, safe


def configure():
    registered.STUDY = STUDY
    registered.FIRST.update(FIRST)
    registered.SECOND.update({name: rules[0] for name, rules in TERMINAL.items()})
    registered.QUESTION_TERMINAL.update({name: rules[1] for name, rules in TERMINAL.items()})
    registered.qualify = qualify_and_audit


if __name__ == "__main__":
    configure()
    raise SystemExit(registered.main())
