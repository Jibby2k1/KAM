"""Independent count-only post-materialization audit for the frozen NOAA arms."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


ARMS = ("full_raw", "full_iso", "target_raw", "target_iso")
BANK_SPLIT = "\n\nShown historical bulletins\n"
QUERY_SPLIT = "\nQuestion\n"
ISSUE = re.compile(r"\d{4} UTC [A-Z]{3} [A-Z]{3} \d{1,2} \d{4}\Z")
END_ISO = re.compile(r"\nRecorded issuer UTC \(ISO\): ([^\n]+)\nForecast valid UTC \(ISO\): ([^\n]+)\Z")
ATCF = re.compile(r"(?:AL|EP)\d{6}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_key_and_times(text):
    head, rest = text.split("\nForecast excerpt\n")
    normalized_head = tuple(" ".join(line.split()) for line in head.splitlines())
    key, = (r.rsplit(" ", 1)[-1] for r in normalized_head if r.startswith("NWS "))
    issue, = (r for r in normalized_head if ISSUE.fullmatch(r))
    issued = datetime.strptime(issue, "%H%M UTC %a %b %d %Y").replace(tzinfo=timezone.utc)
    date = rest.splitlines()[0].split()[2]
    valid_day, valid_hm = date.removesuffix("Z").split("/")
    hour, minute = int(valid_hm[:2]), int(valid_hm[2:])
    next_month = (issued.replace(day=28) + timedelta(days=4)).replace(day=1)
    options = []
    for month in (issued, next_month):
        try:
            valid = month.replace(day=int(valid_day), hour=hour, minute=minute)
        except ValueError:
            continue
        if timedelta(0) <= valid - issued <= timedelta(days=2):
            options.append(valid)
    valid, = options
    require(ATCF.fullmatch(key), "Normalized source key came from an unexpected visible field")
    return key, issued.strftime("%Y-%m-%dT%H:%MZ"), valid.strftime("%Y-%m-%dT%H:%MZ")


def chunks(prompt):
    pref, tail = prompt.split(BANK_SPLIT)
    text_bank, query = tail.split(QUERY_SPLIT)
    # The blank lines inside an original excerpt are preserved.
    docs = tuple(re.split(r"\n\n(?=Bulletin D[0-9A-F]{8}\n)", text_bank))
    key = query.splitlines()[0].removeprefix("Storm ATCF identifier: ")
    require(ATCF.fullmatch(key), "Malformed visible query key")
    return pref, docs, query, key


def verify_arm_rows(raw, variants):
    anchors = {key: value for key, value in raw.items() if key != "prompt"}
    raw_pref, raw_docs, raw_query, target = chunks(raw["prompt"])
    for arm, row in zip(ARMS, variants, strict=True):
        require({k: v for k, v in row.items() if k != "prompt"} == anchors,
                "Private identity or scoring coordinates changed")
        pref, docs, query, key = chunks(row["prompt"])
        require((pref, query, key) == (raw_pref, raw_query, target),
                "Private question or visible query key changed")
        expected_original = (tuple(doc for doc in raw_docs if raw_key_and_times(doc)[0] == target)
                             if arm.startswith("target") else raw_docs)
        if arm.endswith("iso"):
            # Separate parser: find line labels by suffix and reconstruct each date
            # from this and the following calendar month, rather than scanning days.
            ending = [END_ISO.search(doc) for doc in docs]
            require(all(ending), "A normalized field was missing")
            respective = tuple(doc[:mark.start()] for doc, mark in zip(docs, ending, strict=True))
            require(respective == expected_original, "Text crossed the normalization boundary")
            require(all(raw_key_and_times(doc)[1:] == mark.groups()
                        for doc, mark in zip(respective, ending, strict=True)),
                    "Normalized label differs from separately parsed clocks")
        else:
            require(docs == expected_original, "Raw arm changed material outside the filter")


def main(base, original):
    receipt = json.loads((base / "admission.json").read_bytes())
    for rel, commitment in receipt["artifact_commitments"].items():
        payload = (base / rel).read_bytes()
        require((len(payload), sha256(payload).hexdigest()) ==
                (commitment["bytes"], commitment["sha256"]), "Panel pin mismatch")
    total = 0
    for phase, part in (("generated", ("generated", "blind")),
                        ("development", ("blind",)), ("test", ("blind",))):
        if phase == "generated":
            inputs = [base.joinpath(*part, arm + ".json") for arm in ARMS]
        else:
            inputs = [base.joinpath(*part, arm, phase + ".json") for arm in ARMS]
            require(inputs[0].read_bytes() == (original / f"{phase}.json").read_bytes(),
                    "Full/raw file is no longer byte-identical to E142")
        panels = [json.loads(filename.read_bytes()) for filename in inputs]
        for original_pair, *variants in zip(*panels, strict=True):
            require(all(v["pair_id"] == original_pair["pair_id"] and v["block"] == original_pair["block"]
                        for v in variants), "Scoring group changed")
            for raw, *rest in zip(original_pair["views"], *(v["views"] for v in variants), strict=True):
                verify_arm_rows(raw, [raw, *rest])
                total += 1
    require(total == 960, "Wrong number of synthetic plus natural view groups")
    print("Independent calendar, prompt-boundary, and digest checks passed for 960 four-arm view groups.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--e142-blind", type=Path, required=True)
    args = parser.parse_args()
    require(args.e142_blind.resolve().name == "blind", "Expected E142 blind-only input")
    main(args.panel, args.e142_blind)
