"""Role-neutral FEVEROUS document serializer and complete matched header sham."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

LANES = ("bare", "true", "sham")
DOMAIN = b"kam-e636-sham-v1\x00"
LABELS = ("passage: value ", "row header ", "column header ")


def need(condition, code):
    if not condition:
        raise ValueError("e637-" + code)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def document(fields):
    need(len(fields) == 3 and all(type(field) is str for field in fields), "exact-three-string-document")
    return "".join(label + json.dumps(text, ensure_ascii=False, allow_nan=False) + "\n"
                   for label, text in zip(LABELS, fields, strict=True))


def document_fields(text):
    need(type(text) is str, "document-text-type")
    parts = text.split("\n")
    need(len(parts) == 4 and parts[-1] == "" and
         all(line.startswith(label) for line, label in zip(parts[:3], LABELS, strict=True)),
         "exact-document-field-layout")
    values = tuple(json.loads(line[len(label):]) for line, label in zip(parts[:3], LABELS, strict=True))
    need(all(type(value) is str for value in values) and document(values) == text,
         "exact-document-serializer-roundtrip")
    return values


def slot_group(signature, header):
    return (signature[0], header, (bool(signature[1]), bool(signature[2])))


def shuffled(values, headers, bank_sha):
    need(len(values) == len(headers) and bool(values) and all(type(h) is bool for h in headers),
         "complete-sham-inventory-and-explicit-cell-type")
    raw_groups = defaultdict(lambda: defaultdict(list))
    for i, (fields, header) in enumerate(zip(values, headers, strict=True)):
        need(len(fields) == 3 and all(type(text) is str for text in fields), "typed-context-tuple")
        raw_groups[slot_group(fields, header)][tuple(fields[1:])].append(i)

    permutation = list(range(len(values)))
    for (bare, header, present), group in raw_groups.items():
        def stable(anchor):
            raw = encoded([bank_sha, bare, header, present, anchor])
            return sha256(DOMAIN + raw).hexdigest(), raw
        ordered = [i for anchor in sorted(group, key=stable) for i in group[anchor]]
        largest = max(map(len, group.values()))
        for offset, original in enumerate(ordered):
            permutation[original] = ordered[(offset + largest) % len(ordered)]

    need(sorted(permutation) == list(range(len(values))), "full-sham-permutation")
    reassignment = tuple(values[source] for source in permutation)
    seen_by_group = defaultdict(list)
    for i, (source, observed) in enumerate(zip(permutation, reassignment, strict=True)):
        key = slot_group(values[i], headers[i])
        need(key == slot_group(observed, headers[source]), "sham-preserves-exact-bare-type-presence")
        seen_by_group[key].append((values[i][1:], observed[1:]))
    tally = defaultdict(int)
    for members in seen_by_group.values():
        before, after = (Counter(item[i] for item in members) for i in (0, 1))
        need(before == after, "sham-all-anchor-bundles-preserved")
        size = len(members)
        moved = sum(a != b for a, b in members)
        need(moved == size - max(0, 2 * max(before.values()) - size), "exact-maximal-group-sham-motion")
        tally["groups"] += 1
        tally["groups_with_multiple_anchor_bundles"] += len(before) > 1
        tally["groups_moved"] += moved > 0
    motion = [i for i, (old, new) in enumerate(zip(values, reassignment, strict=True)) if old != new]
    summary = {
        "groups": tally["groups"], "groups_with_multiple_anchor_bundles": tally["groups_with_multiple_anchor_bundles"],
        "groups_moved": tally["groups_moved"], "changed_slots": len(motion),
        "changed_header_slots": sum(headers[i] for i in motion),
        "changed_body_slots": sum(not headers[i] for i in motion),
        "changed_slots_by_original_ordinal_quartile": [
            sum((4 * i) // len(values) == band for i in motion) for band in range(4)
        ],
    }
    return reassignment, permutation, summary


def render(values, headers, bank_sha):
    reassignment, pi, report = shuffled(values, headers, bank_sha)
    banks = {
        "bare": [document((value, "", "")) for value, _, _ in values],
        "true": [document(fields) for fields in values],
        "sham": [document(fields) for fields in reassignment],
    }
    need(Counter(banks["true"]) == Counter(banks["sham"])
         and all(banks["sham"][i] == banks["true"][source] for i, source in enumerate(pi)),
         "exact-serialized-contextual-score-multiset")
    return banks, pi, report
