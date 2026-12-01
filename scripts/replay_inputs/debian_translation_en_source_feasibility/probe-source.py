#!/usr/bin/env python3
"""One-block Debian development-only Translation-en source qualification."""

import argparse
import bz2
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import lzma
import os
from pathlib import Path
import re
import subprocess
from types import FunctionType
import unicodedata
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
ARCHIVE = Path("__KAM_LAYOUT_ARCHIVE__")
MATERIAL = Path("__KAM_LAYOUT_MATERIAL__")
REPO = Path("__KAM_LAYOUT_REPO__")
ROSTER = REPO / "scripts/replay_inputs/debian_synopsis_roster/roster_synopsis.py"
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
PUBLIC_SOURCE = RESULTS / "ld-debian-snapshot-main-source-expansion.json"
PUBLIC_MATERIAL = RESULTS / "ld-debian-snapshot-fit-development-materialization.json"
PUB_SOURCE_SHA = "16cea9afecc1c16f0c93b9acaf209192405fb53dca2cd3d0290c6e7a38b0cba9"
ROSTER_SHA = "914d1ec6a08f97a5f4d5e6808593db42f9c34d5b51266be30bee617b52653b44"
INDEX = "main/i18n/Translation-en.bz2"
PACKAGE_INDEX = "main/binary-amd64/Packages.xz"
LOCK = ROOT / "run-lock.json"
MAX_TRANSFER = 16_000_000
TRANSLATION = re.compile(rb"(?m)^Package: ([a-z0-9][a-z0-9+.\-]+)\nDescription-md5: ([a-f0-9]{32})\nDescription-en: ([^\r\n]*)(\n(?: [^\n]*\n?)*)$")
MD5 = re.compile(rb"(?m)^Description-md5: ([a-f0-9]{32})$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
LINK = re.compile(r"https?://|ftp://|www\.|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", re.I)


def sha(path):
    with path.open("rb") as incoming:
        return hashlib.file_digest(incoming, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as out:
        out.write(json.dumps(data, sort_keys=True, indent=2) + "\n")


def source_module():
    assert sha(ROSTER) == ROSTER_SHA
    spec = importlib.util.spec_from_file_location("registered_roster", ROSTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest():
    assert sha(PUBLIC_SOURCE) == PUB_SOURCE_SHA
    pinned = read(PUBLIC_SOURCE)["immutable_evidence_sha256"]
    plan_path = ARCHIVE / "plan.json"
    signed_path = ARCHIVE / "snapshots/signed-budget.json"
    sig_path = ARCHIVE / "snapshots/signature-pins.json"
    qualified = ARCHIVE / "main-qualification.json"
    ledger_path = ARCHIVE / "bounded-fetch-ledger.json"
    plan, signed, signature, qualifier, ledger = map(read, (plan_path, signed_path, sig_path, qualified, ledger_path))
    assert pinned["main-qualification.json"] == sha(qualified)
    assert pinned["bounded-fetch-ledger.json"] == sha(ledger_path) == qualifier["ledger_sha256"]
    assert pinned["signed-budget.json"] == qualifier["signed_budget_sha256"] == ledger["signed_budget_sha256"] == sha(signed_path)
    assert signed["plan_sha256"] == qualifier["plan_sha256"] == sha(plan_path)
    assert signed["signature_receipt_sha256"] == sha(sig_path)
    assert signed["budget_passed"] and signature["negative_control_tampered_cleartext_rejected"]
    days = plan["plan_time_groups"]["development"][:2]
    assert days == sorted(set(days)) and len(days) == 2 and not set(days).intersection(plan["plan_time_groups"]["evaluation"])
    envelopes = {(row["requested_import"], row["codename"]): row for row in signature["releases"]}
    budgets = {(row["requested_import"], row["codename"]): row for row in signed["releases"]}
    assets = []
    for day in days:
        row = envelopes[day, "sid"]
        budget = budgets[day, "sid"]
        assert budget["verified_content_sha256"] == row["verified_content_sha256"]
        assert budget["effective_import"] == row["effective_import"]
        release_path = ARCHIVE / "snapshots" / day / "sid/VerifiedRelease"
        assert sha(release_path) == row["verified_content_sha256"]
        hashes = {}
        mode = False
        for line in release_path.read_text().splitlines():
            if not line.startswith(" "):
                mode = line == "SHA256:"
            if mode and line.startswith(" "):
                checksum, size, name = line.split()
                if name in {INDEX, INDEX.removesuffix(".bz2"), PACKAGE_INDEX}:
                    assert name not in hashes and re.fullmatch("[a-f0-9]{64}", checksum)
                    hashes[name] = {"bytes": int(size), "sha256": checksum}
        assert set(hashes) == {INDEX, INDEX.removesuffix(".bz2"), PACKAGE_INDEX}
        package = hashes[PACKAGE_INDEX]
        assert package == budget["indexes"][PACKAGE_INDEX] and ledger["verified"][package["sha256"]]["ok"]
        effective = row["effective_import"]
        assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", effective)
        url = f"https://snapshot.debian.org/archive/debian/{effective}/dists/sid/{INDEX}"
        assets.append({"development_capture": day, "effective_capture": effective, "translation_url": url,
                       "verified_release_sha256": sha(release_path), "compressed": hashes[INDEX],
                       "plain": hashes[INDEX.removesuffix(".bz2")], "existing_binary_package_index": package})
    assert len({entry["effective_capture"] for entry in assets}) == 2
    assert len({entry["compressed"]["sha256"] for entry in assets}) == 2
    compressed_total = sum(entry["compressed"]["bytes"] for entry in assets)
    assert compressed_total <= MAX_TRANSFER and all(entry["plain"]["bytes"] <= 40_000_000 for entry in assets)
    return {
        "protocol": "kam-ld06-debian-translation-en-source-feasibility-v1",
        "approach": "Secondary naturally authored body wording, with authorship shared with signed package metadata and no independent reviewer claim.",
        "scope": "first two registered development sid effective captures, main Translation-en plus existing amd64 Packages. No ranking/model or evaluation rows.",
        "plan_sha256": sha(plan_path), "signed_budget_sha256": sha(signed_path), "signature_receipt_sha256": sha(sig_path),
        "public_source_release_sha256": sha(PUBLIC_SOURCE), "roster_source_sha256": ROSTER_SHA,
        "assets": assets, "compressed_transfer_cap_bytes": MAX_TRANSFER, "reserved_compressed_bytes": compressed_total,
        "network_contract": "Only one HTTPS attempt per exact dated Debian snapshot URL, redirects capped four and restricted to HTTPS ending at snapshot.debian.org, timeout 45 seconds, curl maxfilesize per object's signed size plus terminal exact length and digest check. Failure ends the run. No decoding before both verified.",
        "selector": "source-only first development transition; existing qualified synopsis gate; unique amd64 binary (Package, Description-md5) matched in both translations with identical md5 and signed synopsis first lines. Traverse unchanged body paragraphs in source order; sentence candidate first then complete paragraph fallback. 5–128 normalized tokens; filter literal exact raw/normalized package/source names, binary/source Versions, URLs or email, contains/is contained in the synopsis, token-set Dice >=0.80, trigram Jaccard >=0.90, exact normalized match to any signed synopsis at either endpoint. Use the first qualifying candidate as one alternate. No ranking or manual target review.",
        "script_sha256": sha(Path(__file__)),
    }


def verify_lock():
    locked = read(LOCK)
    assert locked == manifest()
    return locked


def acquire():
    lock = verify_lock()
    paths = ROOT / "acquisition"
    paths.mkdir(mode=0o700)
    received = []
    for asset in lock["assets"]:
        pin = asset["compressed"]
        target = paths / (pin["sha256"] + ".bz2")
        partial = target.with_suffix(".part")
        rsp = subprocess.run(["/usr/bin/curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "4",
                              "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "8", "--max-time", "45",
                              "--max-filesize", str(pin["bytes"]), "-w", "%{url_effective}", "-o", str(partial),
                              asset["translation_url"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        size = partial.stat().st_size if partial.exists() else 0
        final = urlsplit(rsp.stdout)
        checks = rsp.returncode == 0 and (final.scheme, final.hostname) == ("https", "snapshot.debian.org")
        valid = bool(checks and size == pin["bytes"] and sha(partial) == pin["sha256"])
        received.append({"requested_sha256": pin["sha256"], "expected_bytes": pin["bytes"], "actual_bytes": size,
                         "curl_exit_status": rsp.returncode, "hash_and_length_verified": valid})
        assert sum(entry["actual_bytes"] for entry in received) <= MAX_TRANSFER
        if not valid:
            if partial.exists():
                partial.unlink()
            write(ROOT / "acquisition-receipt.json", {"lock_sha256": sha(LOCK), "attempts": received, "verified": False})
            print(json.dumps({"verified": False, "attempts": received}))
            return False
        partial.rename(target)
    write(ROOT / "acquisition-receipt.json", {"lock_sha256": sha(LOCK), "attempts": received, "verified": True})
    return True


def signed_binary(asset, targets, roster):
    pin = asset["existing_binary_package_index"]
    path = ARCHIVE / "indexes" / (pin["sha256"] + ".xz")
    assert path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"]
    catalog, _, _ = roster.scan(path, targets)
    with lzma.open(path, "rb") as stream:
        raw = stream.read()
    references, normalized_synopses = defaultdict(set), set()
    for block in raw.split(b"\n\n"):
        fields = roster.meaningful_types(block)
        if fields is None:
            continue
        normalized_synopses.add(roster.lexical_tokens(fields.get(b"Description", b"")))
        name = fields[b"Package"]
        if name in targets:
            hashes = MD5.findall(block)
            assert len(hashes) <= 1
            references[name].add(hashes[0] if hashes else None)
    return catalog, {name: next(iter(keys)) for name, keys in references.items() if len(keys) == 1 and None not in keys}, normalized_synopses


def read_translations(asset, targets):
    compressed, plain_pin = asset["compressed"], asset["plain"]
    path = ROOT / "acquisition" / (compressed["sha256"] + ".bz2")
    assert path.stat().st_size == compressed["bytes"] and sha(path) == compressed["sha256"]
    with bz2.open(path, "rb") as stream:
        raw = stream.read(plain_pin["bytes"] + 1)
    assert len(raw) == plain_pin["bytes"] and hashlib.sha256(raw).hexdigest() == plain_pin["sha256"]
    wanted = defaultdict(set)
    blocks, matched = 0, 0
    for stanza in raw.rstrip(b"\n").split(b"\n\n"):
        blocks += 1
        first = stanza.split(b"\n", 1)[0]
        if not first.startswith(b"Package: ") or first[9:] not in targets:
            continue
        matched += 1
        item = TRANSLATION.fullmatch(stanza.rstrip(b"\n"))
        if item:
            package, md5, synopsis, body = item.groups()
            wanted[package, md5].add((synopsis, body))
    return wanted, {"translation_stanzas": blocks, "requested_package_stanzas": matched, "parsed_signed_package_md5_keys": len(wanted)}


def paragraphs(body):
    parts, segment = [], []
    for line in body.decode("utf-8").splitlines():
        clean = line.lstrip(" ").strip()
        if clean == "." or not clean:
            if segment:
                parts.append(" ".join(segment))
                segment.clear()
        else:
            segment.append(clean)
    if segment:
        parts.append(" ".join(segment))
    return parts


def normalized_grams(words):
    phrase = " " + " ".join(words) + " "
    return {phrase[i:i+3] for i in range(len(phrase)-2)}


def candidates(body):
    emitted = set()
    for paragraph in paragraphs(body):
        for candidate in (*SENTENCE_END.split(paragraph), paragraph):
            if candidate not in emitted:
                emitted.add(candidate)
                yield candidate


def choose(body, roster, synopsis, names, versions, registry, filtered):
    synopsis_set = set(synopsis)
    synopsis_grams = normalized_grams(synopsis)
    for text in candidates(body):
        words = roster.lexical_tokens(text.encode())
        if not 5 <= len(words) <= 128:
            filtered["outside_token_range"] += 1
            continue
        folded = unicodedata.normalize("NFKC", text).casefold()
        if LINK.search(folded):
            filtered["url_or_email"] += 1
            continue
        if any(name.decode("ascii").casefold() in folded or roster.subsequence(words, roster.lexical_tokens(name)) for name in names):
            filtered["literal_package_or_source"] += 1
            continue
        if any(version.decode("ascii").casefold() in folded for version in versions):
            filtered["literal_version"] += 1
            continue
        if roster.subsequence(words, synopsis) or roster.subsequence(synopsis, words) or words in registry:
            filtered["exact_catalogue_clue"] += 1
            continue
        word_set = set(words)
        grams = normalized_grams(words)
        if (2 * len(word_set & synopsis_set) >= .8 * (len(word_set) + len(synopsis_set))
            or len(grams & synopsis_grams) >= .9 * len(grams | synopsis_grams)):
            filtered["near_verbatim_clue"] += 1
            continue
        return words
    return None


def qualify():
    lock = verify_lock()
    acquisition = ROOT / "acquisition-receipt.json"
    evidence = read(acquisition)
    assert evidence["lock_sha256"] == sha(LOCK) and evidence["verified"] and len(evidence["attempts"]) == 2
    assert all(result["hash_and_length_verified"] for result in evidence["attempts"])
    roster = source_module()
    release = read(PUBLIC_MATERIAL)
    assert release["materialization_receipt_sha256"] == sha(MATERIAL / "aggregate-receipt.json") == roster.MATERIALIZATION_SHA
    assert release["independent_readback_receipt_sha256"] == sha(MATERIAL / "readback-receipt.json") == roster.READBACK_SHA
    assert release["registered_source_qualification"]["sha256"] == sha(PUBLIC_SOURCE)
    plan = read(ARCHIVE / "plan.json")
    load_dev = FunctionType(roster.extract_roster.__code__, dict(vars(roster), PHASES=("development",)))
    rows = load_dev(MATERIAL, release, plan)["development"]
    days = tuple(asset["development_capture"] for asset in lock["assets"])
    first = {case: row for case, row in rows.items() if row[-2:] == days}
    targets = {row[0] for row in first.values()}
    packages, references, registry = {}, {}, set()
    for asset in lock["assets"]:
        day = asset["development_capture"]
        packages[day], references[day], cues = signed_binary(asset, targets, roster)
        registry.update(cues)
    qualified, _ = roster.synopsis_gate({"development": first}, packages, plan["minimum_components"])
    admitted = qualified["development"]
    assert len(admitted) == 168
    targets = {first[case][0] for case in admitted}
    translations = [read_translations(asset, targets) for asset in lock["assets"]]
    counts, exclusions, lengths = Counter(), Counter(), []
    for case in admitted:
        name, old, new, _, left, right = first[case]
        first_md5, second_md5 = (references[day].get(name) for day in days)
        if first_md5 is None or second_md5 is None:
            continue
        counts["unique_binary_package_md5_both"] += 1
        pair = [translation.get((name, md5), ()) for (translation, _), md5 in zip(translations, (first_md5, second_md5), strict=True)]
        if not all(len(values) == 1 for values in pair):
            continue
        counts["unique_translation_joins_both"] += 1
        if first_md5 != second_md5:
            continue
        counts["stable_md5_both_dates"] += 1
        a, b = [next(iter(values)) for values in pair]
        early, late = packages[left][name], packages[right][name]
        cue = roster.lexical_tokens(early[3])
        if a != b or roster.lexical_tokens(a[0]) != cue:
            continue
        counts["signed_cross_index_synopsis_and_body_agree"] += 1
        alternate = choose(a[1], roster, cue, {name, early[1], late[1]}, {old, new, early[2], late[2]}, registry, exclusions)
        if alternate:
            counts["one_published_alternate_qualified"] += 1
            lengths.append(len(alternate))
    ordered = sorted(lengths)
    metrics = {"min": ordered[0], "median": ordered[(len(ordered)-1)//2], "max": ordered[-1]} if ordered else {}
    write(ROOT / "source-aggregate.json", {
        "protocol": lock["protocol"], "scope": lock["scope"], "lock_sha256": sha(LOCK), "build_sha256": sha(Path(__file__)),
        "acquisition_receipt_sha256": sha(acquisition),
        "signed_translation_compressed_plain_hashes": [{key: row[key] for key in ("compressed", "plain", "verified_release_sha256")} for row in lock["assets"]],
        "actual_verified_compressed_bytes": sum(row["actual_bytes"] for row in evidence["attempts"]),
        "development_input_count_in_first_block": len(first), "registered_eligible_synopsis_count": len(admitted),
        "source_join_counts": dict(counts), "source_rejected_candidate_counts": dict(exclusions),
        "qualified_alternate_token_lengths": metrics, "catalog_summaries": [summary for _, summary in translations],
        "natural_evaluation_catalogs_rows_and_outcomes_opened": 0, "learned_models_fit_or_evaluated": 0,
        "independent_human_wording_validated": False,
        "wording_stratum": "Naturally authored alternate candidates in signed package metadata with shared source authorship. Semantic uniqueness and independent human wording remain unvalidated.",
    })


def main():
    assert __debug__
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "acquire", "qualify"))
    args = parser.parse_args()
    if args.stage == "freeze":
        write(LOCK, manifest())
    elif args.stage == "acquire":
        if not acquire():
            raise SystemExit(3)
    else:
        qualify()


if __name__ == "__main__":
    main()
