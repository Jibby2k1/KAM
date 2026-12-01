"""Count-only independent readback of each selected, authored VitaminC case."""
from collections import Counter
from pathlib import Path
from unicodedata import normalize
import json

from inspect_release import chosen_members, row_parts
from qualify import audit, check, hash_bytes


def runes(text):
    word = []
    for rune in normalize("NFC", text):
        if rune.isalnum() or rune == "_":
            word.append(rune)
        else:
            if word:
                yield "".join(word)
                word.clear()
            if not rune.isspace():
                yield rune
    if word:
        yield "".join(word)


def records(release_dir, name, phase):
    archive = release_dir / (name + ".zip")
    _, _, raw = next(chosen_members(archive, name, (phase,)))
    return row_parts(raw)


def audit_cases(base, checkout):
    source = base / "receipts" / "capacity.json"
    archived = base / "private"
    receipt, chosen = audit(archived, checkout)
    check(receipt == json.loads(source.read_bytes()), "capacity receipt replay mismatch")
    result = {}
    observed_cases = set()
    observed_rows = set()
    for phase, panel in chosen.items():
        author_release = "vitaminc" if phase == "dev" else "vitaminc_real"
        expected_ids = {identifier for row in panel for identifier in row["source_ids"]}
        subset = {row["unique_id"]: row for row in records(archived, author_release, phase)
                  if row["unique_id"] in expected_ids}
        flags = {row["case_id"]: row for row in records(archived, "vitaminc_flagging", phase)}
        totals = Counter()
        for entry in panel:
            a, b = (subset[uid] for uid in entry["source_ids"])
            check(entry["case"] not in observed_cases, "author case repeated")
            check(not observed_rows.intersection(entry["source_ids"]), "author row repeated")
            observed_cases.add(entry["case"])
            observed_rows.update(entry["source_ids"])
            check((a["case_id"], b["case_id"]) == (entry["case"], entry["case"]), "case identity differs")
            check(a["claim"] == b["claim"], "selected original claims differ")
            check(a["label"] != b["label"] and {a["label"], b["label"]} == {"SUPPORTS", "REFUTES"},
                  "selected pair has an invalid label set")
            ordered = (a, b) if a["label"] == "SUPPORTS" else (b, a)
            check(tuple(row["evidence"] for row in ordered) == entry["texts"], "original evidence differed")
            check(phase != "dev" or all(row.get("revision_type") == "real" for row in ordered),
                  "non-native row entered development")
            flag = flags[entry["case"]]
            check(all(row["wiki_revision_id"] == flag["wiki_revision_id"] == entry["revision"]
                      and row["page"] == flag["page"] == entry["page"] for row in ordered),
                  "witness lineage mismatch")
            supporter = "sent_a" if entry["direction"] == "support_earlier" else "sent_b"
            refuter = "sent_b" if supporter == "sent_a" else "sent_a"
            check(tuple(runes(ordered[0]["evidence"])) == tuple(runes(flag[supporter]))
                  and tuple(runes(ordered[1]["evidence"])) == tuple(runes(flag[refuter])), "ordered witness differs")
            totals["unchanged_claim_pairs"] += 1
            totals["native_publisher_evidence_rows"] += 2
            totals["independently_confirmed_ordered_author_witnesses"] += 1
        result[phase] = dict(totals)
    return {"source_capacity_sha256": hash_bytes(source.read_bytes()), "by_phase": result}


def main():
    base = Path(__file__).resolve().parent
    checkout = Path("/private/tmp/kam-dec01-public.qux912")
    report = audit_cases(base, checkout)
    with (base / "receipts" / "selected-case-readback.json").open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
