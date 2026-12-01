"""Offline exact source pair and article capacity audit for official VitaminC."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
from unicodedata import normalize
from urllib.parse import unquote, urlsplit

from inspect_release import chosen_members, row_parts

HERE = Path(__file__).resolve().parent
KEY_FIELDS = ("page", "case_id", "wiki_revision_id")
CLASSES = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}
PHASES = ("test", "dev")
FLOORS = {"test": (512, 64), "dev": (64, 16)}
ARCHIVE_HASHES = {
    "vitaminc_real": "04cce67d000a61fd83885d68924210dd08f3d0ac91fde9f5a4b0bfb768339418",
    "vitaminc": "49d82dc1690cbee420d18e2c26f687a7937710bb211845d2571430dfd4dc0337",
    "vitaminc_flagging": "7e13400c6c2f1aeca8a084eedbdbb3dff797d3660c93b9229fdeb85ebd82006e",
}
WORDS = re.compile(r"\w+|[^\w\s]")
ARROWS = re.compile(r"\{\*\|(.*?)\}", re.S)


def check(ok, failure):
    if not ok:
        raise ValueError(failure)


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def nfc_space(text):
    return " ".join(normalize("NFC", text).split())


def cmp_tokens(text):
    return tuple(WORDS.findall(normalize("NFC", text)))


def folded(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def article_title(raw):
    if raw.startswith(("https://", "http://")):
        parsed = urlsplit(raw)
        if parsed.hostname == "en.wikipedia.org" and parsed.path.startswith("/wiki/"):
            raw = unquote(parsed.path.removeprefix("/wiki/"))
    return folded(raw.replace("_", " "))


def edit_key(row):
    return tuple(row[x] for x in KEY_FIELDS)


def bytes_hash(parent, name):
    return hash_bytes((parent / name).read_bytes())


def load_release(root, release, phase, member_hashes):
    members = list(chosen_members(root / (release + ".zip"), release, (phase,)))
    check(len(members) == 1, "required author member missing")
    _, filename, contents = members[0]
    member_hashes[filename] = {"sha256": hash_bytes(contents), "bytes": len(contents)}
    return row_parts(contents)


def archive_commitments(root):
    commits = {}
    for release, expected in ARCHIVE_HASHES.items():
        name = release + ".zip"
        actual = bytes_hash(root, name)
        check(actual == expected, "official archive digest mismatch")
        commits[name] = {"sha256": actual, "bytes": (root / name).stat().st_size}
    return commits


def load_reservations(repo, source_lock):
    paths = source_lock["reservation_source_sha256"]
    payloads = {}
    for path, expected in paths.items():
        source = (repo / path).read_bytes()
        check(hash_bytes(source) == expected, "tracked source reservation digest mismatch")
        payloads[Path(path).name] = source
    pilot = json.loads(payloads["geometry-pilot.json"])["pilot_reservations"]
    old = payloads["excluded_titles.txt"].decode().splitlines()
    check(len(pilot) == 192 and len(old) == 28798, "tracked reservation cardinality mismatch")
    titles = {article_title(raw) for raw in [row["endpoint_title"] for row in pilot] + old}
    ids = {str(row["id"]) for row in pilot}
    return titles - {""}, ids, {"pilot_rows": len(pilot), "fullwiki_rows": len(old),
                               "normalized_titles": len(titles - {""}), "pilot_question_ids": len(ids)}


def arrows_corroborate(witness):
    contents = witness["diff_viz"]
    matches = list(ARROWS.finditer(contents))
    if not matches or any(m[1].count("->") != 1 for m in matches):
        return False
    a = ARROWS.sub(lambda m: m[1].split("->", 1)[0].strip(" *|"), contents)
    b = ARROWS.sub(lambda m: m[1].split("->", 1)[1].strip(" *|"), contents)
    return cmp_tokens(a) == cmp_tokens(witness["sent_a"]) and cmp_tokens(b) == cmp_tokens(witness["sent_b"])


def dedup(rows, stats):
    observed_rows = set()
    observed_ids = set()
    for row in rows:
        identifier = row["unique_id"]
        fingerprint = tuple(sorted(row.items()))
        if fingerprint in observed_rows:
            stats["exact_duplicate_rows"] += 1
            continue
        check(identifier not in observed_ids, "distinct original rows share an author row ID")
        observed_rows.add(fingerprint)
        observed_ids.add(identifier)
        yield row


def parse_phase(root, phase, member_hashes):
    counts = Counter()
    labels = Counter()
    cases = defaultdict(list)
    release = "vitaminc_real" if phase == "test" else "vitaminc"
    for row in dedup(load_release(root, release, phase, member_hashes), counts):
        counts["official_rows"] += 1
        if phase == "dev":
            if row["revision_type"] == "synthetic":
                check("wiki_revision_id" not in row and "FEVER_id" in row, "inconsistent author synthetic flag")
                counts["official_synthetic_rows_excluded"] += 1
                continue
            check(row["revision_type"] == "real", "unknown author partition flag")
        check("FEVER_id" not in row and "wiki_revision_id" in row, "native article provenance missing")
        check(bool(re.fullmatch("[1-9][0-9]*", row["wiki_revision_id"])), "invalid author wiki revision key")
        check(row["label"] in CLASSES, "unknown official fact verification label")
        counts["native_rows"] += 1
        labels[row["label"]] += 1
        cases[(*edit_key(row), nfc_space(row["claim"]))].append(row)
    witnesses = defaultdict(list)
    for flag in load_release(root, "vitaminc_flagging", phase, member_hashes):
        witnesses[edit_key(flag)].append(flag)
    counts.update(witness_rows=sum(map(len, witnesses.values())), witness_keys=len(witnesses))
    counts["native_claim_edit_groups"] = len(cases)
    matched = []
    for (page, case_id, revision, claim), rows in cases.items():
        if len(rows) != 2 or {r["label"] for r in rows} != {"SUPPORTS", "REFUTES"}:
            counts["neutral_or_ambiguous_claim_edit_groups"] += 1
            continue
        counts["exact_claim_support_refute_dyads"] += 1
        found = witnesses.get((page, case_id, revision), ())
        if len(found) != 1:
            counts["missing_or_ambiguous_author_witness"] += 1
            continue
        counts["unique_witness_key"] += 1
        (witness,) = found
        if witness["label"] != "factual":
            counts["witness_not_factual"] += 1
            continue
        evidence = {row["label"]: row["evidence"] for row in rows}
        supports, refutes = (evidence[key] for key in ("SUPPORTS", "REFUTES"))
        a, b = (cmp_tokens(witness[key]) for key in ("sent_a", "sent_b"))
        s, r = map(cmp_tokens, (supports, refutes))
        if not claim or not s or not r or s == r or {s, r} != {a, b}:
            counts["no_two_sided_exact_token_witness"] += 1
            continue
        counts["two_sided_exact_tokens"] += 1
        strict = {nfc_space(supports), nfc_space(refutes)} == {
            nfc_space(witness["sent_a"]), nfc_space(witness["sent_b"]),
        }
        counts["two_sided_exact_nfc_space"] += strict
        ordered_arrow = arrows_corroborate(witness)
        counts["ordered_arrow_reconstruction"] += ordered_arrow
        direction = "support_earlier" if s == a else "support_later"
        counts[direction] += 1
        matched.append({"phase": phase, "page": page, "case": case_id, "revision": revision, "claim": claim,
                        "texts": (supports, refutes), "direction": direction, "strict": strict,
                        "arrow": ordered_arrow, "source_ids": tuple(row["unique_id"] for row in rows)})
    return matched, {"counts": dict(counts), "native_labels": dict(labels)}


def components(rows, titles, prior_ids):
    parents = {}
    owners = {}
    row_keys = []
    for row in rows:
        page = article_title(row["page"])
        check(bool(page), "empty article title")
        parents.setdefault(page, page)
        keys = [
            ("revision", row["revision"]), ("claim", folded(row["claim"])),
            *[("evidence", folded(text)) for text in row["texts"]],
        ]
        for key in keys:
            owners.setdefault(key, page)
        row_keys.append((page, keys))

    def root(page):
        while parents[page] != page:
            parents[page] = parents[parents[page]]
            page = parents[page]
        return page

    for page, keys in row_keys:
        for key in keys:
            a, b = sorted((root(page), root(owners[key])))
            parents[b] = a

    excluded_titles = {root(page) for page in parents.keys() & titles}
    excluded_ids = set()
    for row, (page, _) in zip(rows, row_keys):
        if set(row["source_ids"]) & prior_ids:
            excluded_ids.add(root(page))
    excluded = excluded_titles | excluded_ids
    for row, (page, _) in zip(rows, row_keys):
        row["component"] = root(page)
    return excluded, {
        "exact_distinct_normalized_article_titles": len(parents),
        "exact_component_count_before_exclusion": len({root(page) for page in parents}),
        "matched_tracked_reservation_titles": len(parents.keys() & titles),
        "title_excluded_components": len(excluded_titles),
        "literal_id_collision_excluded_components": len(excluded_ids),
        "total_reserved_components": len(excluded),
    }


def priority(phase, text):
    return hash_bytes(("kam-vitaminc-native-source-v1/" + phase + "\0" + text).encode())


def assign(rows, excluded):
    pools = {phase: defaultdict(list) for phase in PHASES}
    for row in rows:
        if row["component"] not in excluded:
            pools[row["phase"]][row["component"]].append(row)
    overlaps = pools["test"].keys() & pools["dev"].keys()
    summary = {"cross_phase_components_reserved_for_test": len(overlaps), "phase": {}}
    for key in overlaps:
        del pools["dev"][key]
    selected = {}
    for phase in PHASES:
        pool = pools[phase]
        target, directional_floor = FLOORS[phase]
        order = sorted(pool, key=lambda name: priority(phase, name))
        sides = {key: {r["direction"] for r in pool[key]} for key in order}
        directions = ("support_earlier", "support_later")
        available = Counter(side for key in order for side in sides[key])
        picked = {}
        for direction in directions:
            eligible = sorted(
                (key for key in order if direction in sides[key] and key not in picked),
                key=lambda key: (len(sides[key]), priority(phase, key)),
            )
            for key in eligible[:directional_floor]:
                picked[key] = direction

        enough = (len(order) >= target and len(picked) == 2 * directional_floor)
        if enough:
            selected[phase] = []
            for key in order:
                if len(picked) == target:
                    break
                if key not in picked:
                    picked[key] = None
            for key, direction in picked.items():
                choices = [row for row in pool[key] if direction is None or row["direction"] == direction]
                winner = min(choices, key=lambda row: priority(
                    phase, "\0".join((row["revision"], row["case"], row["claim"]))))
                selected[phase].append(winner)
        else:
            selected[phase] = []
        summary["phase"][phase] = {
            "unreserved_capacity_components": len(order),
            "quotas_available_by_direction": dict(available),
            "max_disjoint_quota_assignments_up_to_gate": min(2 * directional_floor, len(picked)),
            "target_components": target,
            "min_per_direction": directional_floor,
            "capacity_passed": enough,
            "selected_components": len(selected[phase]),
            "selected_directions": dict(Counter(r["direction"] for r in selected[phase])),
        }
        if enough:
            widths = sorted(
                len(row["claim"].split()) + len(text.split())
                for row in selected[phase] for text in row["texts"]
            )
            summary["phase"][phase]["selected_claim_plus_evidence_words"] = {
                "minimum": widths[0], "median": widths[len(widths) // 2],
                "p95": widths[len(widths) * 95 // 100], "maximum": widths[-1],
            }
            assignments = "\n".join("\t".join(
                (row["component"], row["case"], row["revision"], *row["source_ids"])
            ) for row in selected[phase])
            summary["phase"][phase]["private_selection_sha256"] = hash_bytes(assignments.encode())
    summary["source_gate_passed"] = all(summary["phase"][phase]["capacity_passed"] for phase in PHASES)
    return summary, selected


def fixture():
    check(cmp_tokens("Lexical port (a), x") == cmp_tokens("Lexical port(a) ,x"), "formatter fixture failed")
    check(cmp_tokens("con tent") != cmp_tokens("content"), "formatter merged a word boundary")
    check(cmp_tokens("2024") != cmp_tokens("2025"), "formatter lost a changed digit")
    check(cmp_tokens("A?") != cmp_tokens("a?"), "formatter lost case")
    check(cmp_tokens("A?") != cmp_tokens("A!"), "formatter lost punctuation")
    check(article_title("https://en.wikipedia.org/wiki/A_b") == article_title("A b"), "title fixture failed")


def audit(release_dir, repo):
    fixture()
    source_lock = json.loads((HERE / "source-lock.json").read_text())
    check(bytes_hash(HERE, "PROTOCOL.md") == source_lock["protocol_sha256"], "protocol digest mismatch")
    check(bytes_hash(release_dir, "DATA_LICENSE") ==
          "153a128e86c7d0e978243c8c8994dbb5fba9081a36f8d380cd1f5994699e369e",
          "official data-license content mismatch")
    archives = archive_commitments(release_dir)
    titles, pilot_ids, references = load_reservations(repo, source_lock)
    rows = []
    metrics = {}
    member_hashes = {}
    for phase in PHASES:
        parsed, stats = parse_phase(release_dir, phase, member_hashes)
        rows.extend(parsed)
        metrics[phase] = stats
    excluded, structure = components(rows, titles, pilot_ids)
    structure.update(references)
    byte_style, _ = assign([row for row in rows if row["strict"]], excluded)
    token_style, chosen = assign(rows, excluded)
    report = {
        "phase_schema": metrics,
        "reservation_and_article_components": structure,
        "capacity_exact_nfc_and_whitespace": byte_style,
        "capacity_exact_tokens": token_style,
        "official_archives": archives,
        "official_archive_members_read": member_hashes,
        "commitments": {name: bytes_hash(HERE, name) for name in (
            "source-lock.json", "PROTOCOL.md", "FORMATTER-INTERPRETATION.md", "inspect_release.py", "qualify.py",
        )},
        "source_trial_only": True,
        "tokenizer_admission": "future exact prompt rendering gate",
    }
    return report, chosen


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--reservation-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, _ = audit(args.release_dir, args.reservation_checkout)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
