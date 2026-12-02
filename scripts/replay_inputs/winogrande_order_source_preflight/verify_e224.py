"""Independently replay E224 native components and the two local role schemas."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import re
from stat import S_IMODE
from unicodedata import normalize
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROLES = ("calibration", "held")
PROJECTION = ("qID", "sentence", "option1", "option2")
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
TERM = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*|\S")
BLANK = None
DELEX = ("option",)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hex_digest(data):
    return sha256(data).hexdigest()


def checked_json(path, expected):
    raw = path.read_bytes()
    require(hex_digest(raw) == expected, "committed role or receipt digest changed")
    return json.loads(raw)


def sig(domain, *parts):
    string = json.dumps([domain, *parts], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    return hex_digest(string.encode("utf8"))


def fold(s):
    return " ".join(normalize("NFKC", s).casefold().split())


def each_member(archive_path, cfg, receipt):
    require(archive_path.stat().st_size == cfg["archive_bytes"], "native archive length changed")
    require(hex_digest(archive_path.read_bytes()) == cfg["archive_sha256"], "native archive digest changed")
    with ZipFile(archive_path) as z:
        for role in ROLES:
            n = cfg["members"][role]["rows"]
            name = cfg["members"][role]["data"]
            require(name == receipt["member_reads"][role]["member"], "unexpected read member name")
            content = z.read(name)
            require(len(content) <= cfg["members"][role]["inflated_byte_cap"]
                    and hex_digest(content) == receipt["member_reads"][role]["inflated_sha256"], "native field stream changed")
            rows = [json.loads(line) for line in content.decode("utf-8-sig").split("\n") if line]
            require(len(rows) == n, "official denominator differs")
            for ordinal, row in enumerate(rows):
                yield (role, ordinal), tuple(row[key] for key in PROJECTION)


def skeleton(sentence, options, floor):
    left, right = sentence.split("_", 1)
    seq = (*TERM.findall(fold(left)), BLANK, *TERM.findall(fold(right)))
    replacements = {tuple(TERM.findall(fold(s))) for s in options}
    replacements.discard(())
    output = []
    cursor = 0
    while cursor < len(seq):
        best = max((len(m) for m in replacements if seq[cursor:cursor + len(m)] == m), default=0)
        if best > 0:
            output.append(DELEX)
            cursor += best
        else:
            output.append(seq[cursor])
            cursor += 1
    words = sum(isinstance(word, str) and bool(WORD.fullmatch(word)) for word in output)
    return tuple(output) if words >= floor else None


def independent_components(native, cfg):
    require(cfg["official_group_field"] is None, "replay covers the realized absence of official group IDs")
    bucket = defaultdict(set)
    ptr = defaultdict(list)
    for coord, (_, sentence, a, b) in native.items():
        values = {"sentence": fold(sentence), "unordered_options": tuple(sorted((fold(a), fold(b)))),
                  "skeleton": skeleton(sentence, (a, b), cfg["minimum_skeleton_lexical_words_after_delexicalization"])}
        for field, value in values.items():
            if value is not None:
                key = (field, value)
                bucket[key].add(coord)
                ptr[coord].append(key)
    remaining = set(native)
    accounted = set()
    partition = defaultdict(list)
    while remaining:
        start = remaining.pop()
        pending = deque([start])
        component = [start]
        while pending:
            coord = pending.popleft()
            for key in ptr[coord]:
                if key not in accounted:
                    accounted.add(key)
                    new = bucket[key] & remaining
                    pending.extend(new)
                    remaining.difference_update(new)
                    component.extend(new)
        members = sorted(component)
        stamp = sig(cfg["domains"]["component"], members)
        partition[stamp] = members
    return partition, bucket


def replacement_counts(native, picked, linked, window):
    # Index each eligible masked position by replacing its word with a sentinel.
    # Reconstruct group pair counts from the exact substitution variants.
    transformed = defaultdict(list)
    for coord, (_, sent, _, _) in native.items():
        left, right = sent.split("_", 1)
        l, r = WORD.findall(fold(left)), WORD.findall(fold(right))
        terms = (*l, BLANK, *r)
        for q, term in enumerate(terms):
            if abs(q - len(l)) > window:
                transformed[q, terms[:q] + (DELEX,) + terms[q + 1:]].append((coord, term))
    out = Counter()
    for items in transformed.values():
        if len(items) < 2:
            continue
        for i, (coord, term) in enumerate(items):
            for rival, rival_term in items[:i]:
                if rival_term == term:
                    continue
                if coord[0] == rival[0]:
                    out["within_held_pairs" if coord[0] == "held" else "within_calibration_pool_pairs"] += 1
                else:
                    out["cross_pool_pairs"] += 1
                    out["cross_registered_distinct_components"] += linked[coord] != linked[rival]
                    out["cross_selected_calibration_pairs"] += coord in picked or rival in picked
    return out


def orientation_replay(role, roster, native, cfg):
    bins = defaultdict(list)
    w = cfg["visible_length_whitespace_bucket_width"]
    for coordinate in roster:
        _, s, a, b = native[coordinate]
        length = sum(len(fold(field).split()) for field in (s, a, b))
        bins[length // w].append(coordinate)
    domains = cfg["domains"]
    odd = [n for n, rows in sorted(bins.items()) if len(rows) % 2]
    odd.sort(key=lambda k: sig(domains["orientation_odd_buckets"], role, k))
    flips = set(odd[:len(odd) // 2])
    result = {}
    hist = {}
    for length, rows in bins.items():
        samples = sorted(rows, key=lambda c: (sig(domains["orientation_rows"], *c), c[1]))
        cutoff = len(rows) // 2 + int(length in flips)
        hist[str(length)] = {"forward": cutoff, "mirror": len(rows) - cutoff}
        result.update((coord, "forward" if i < cutoff else "mirror") for i, coord in enumerate(samples))
    return result, hist


def verify_roles(args, cfg, receipt, native, partition):
    linked = {coord: d for d, members in partition.items() for coord in members}
    train = {d: members for d, members in partition.items() if all(c[0] == "calibration" for c in members)}
    held = [coord for coord in native if coord[0] == "held"]
    held_groups = {linked[c] for c in held}
    counted = receipt["component_counts"]
    all_held_only = sum(all(c[0] == "held" for c in items) for items in partition.values())
    expected_train_exclusions = sum(c[0] == "calibration" and d in held_groups for d, items in partition.items() for c in items)
    require((len(partition), len(train), all_held_only, len(held_groups) - all_held_only, expected_train_exclusions)
            == (counted["across_union"], counted["train_only"], counted["held_only"], counted["mixed"],
                counted["train_rows_excluded_for_held_connection"])
            and len(held_groups) == receipt["source_roles"]["held"]["selected_components"], "component totals differ")
    cal_components = sorted(train, key=lambda d: sig(cfg["domains"]["calibration_component_rank"], d))
    cal_components = cal_components[:cfg["calibration_components"]]
    cal = [min(train[d], key=lambda c: (sig(cfg["domains"]["calibration_in_component"], *c), c)) for d in cal_components]
    require(set(cal_components).isdisjoint(held_groups), "roster component leak")
    selected = {"calibration": cal, "held": held}
    counts = {}
    for role in ROLES:
        pinned = receipt["private_commitments"][role]
        paths = [args.qualification / role / "reader-private" / "source.json",
                 args.qualification / role / "scorer-private" / "join.json"]
        for path in paths:
            require(S_IMODE(path.stat().st_mode) == 0o600 and S_IMODE(path.parent.stat().st_mode) == 0o700,
                    "role custody permissions differ")
        reader = checked_json(paths[0], pinned["blind_source_sha256"])
        scorer = checked_json(paths[1], pinned["scorer_join_sha256"])
        roster = selected[role]
        orientations, hist = orientation_replay(role, roster, native, cfg)
        observed = receipt["source_roles"][role]
        require(hist == observed["one_pass_by_visible_length_bucket"], "visible-length orientation counts differ")
        group_count = len({linked[coord] for coord in roster})
        require(group_count == observed["selected_components"], "selected component count differs")
        for doc in (reader, scorer):
            require(doc["rows"] == len(doc["records"]) == len(roster) and doc["role"] == role, "role shape differs")
        for i, coord in enumerate(roster):
            _, ordinal = coord
            qid, sentence, a, b = native[coord]
            fixed = orientations[coord]
            require(reader["records"][i] == {"id": i, "sentence": sentence, "options": [a, b], "fixed_one_pass_order": fixed},
                    "reader order or official visible field differs")
            require(scorer["records"][i] == {"id": i, "publisher_ordinal": ordinal, "publisher_qid": qid,
                                             "component": linked[coord], "fixed_one_pass_order": fixed},
                    "scorer custody join differs")
        counts[role] = {"rows_verified": len(roster), "components_verified": group_count, "bucket_balance_verified": True}
    pairs = replacement_counts(native, set(cal), linked, cfg["one_token_audit_window_each_side_of_blank"])
    expected_audit = receipt["near_replacement_audit"]
    require({key: pairs[key] for key in expected_audit} == expected_audit, "separate near-replacement audit differs")
    return counts


def main(args):
    cfg = json.loads((HERE / "SOURCE_LOCK_E224.json").read_bytes())
    receipt = checked_json(args.qualification / "qualification.json", args.qualification_sha)
    require(receipt["status"] == "qualified" and all(receipt["gates"].values()), "source gates not all passed")
    require(not receipt["leaderboard_test_member_opened"] and not receipt["official_label_sidecars_opened"],
            "registered member boundary differs")
    native = dict(each_member(args.archive, cfg, receipt))
    partition, bucket = independent_components(native, cfg)
    for key, reported in receipt["group_link_counts"].items():
        matches = [rows for (tag, _), rows in bucket.items() if tag == key and len(rows) > 1]
        require(reported == {"linked_key_buckets": len(matches),
                             "linked_rows_per_key_summed": sum(map(len, matches)),
                             "cross_split_key_buckets": sum(len({r[0] for r in rows}) == 2 for rows in matches)},
                "independent source link counters differ")
    roles = verify_roles(args, cfg, receipt, native, partition)
    result = {"study": cfg["study"], "qualification_sha256": args.qualification_sha, "qualified_members_only": 2,
              "registered_component_graph_exact": True, "native_roles_exact": roles,
              "official_label_sidecars_opened": False, "leaderboard_members_opened": False,
              "protected_join_verified_locally": True, "rows_exported": 0, "model_outputs_opened_or_generated": 0,
              "separate_replacement_audit_exact": True, "source_code_sha256": hex_digest(Path(__file__).read_bytes())}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--qualification", type=Path, required=True)
    p.add_argument("--qualification-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
