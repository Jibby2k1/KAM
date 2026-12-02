"""Authenticate and qualify the two preregistered native WinoGrande rows offline."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from unicodedata import normalize
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile


HERE = Path(__file__).resolve().parent
ROLES = ("calibration", "held")
WORD = r"[^\W_]+(?:['’\-][^\W_]+)*"
TOKEN = re.compile(rf"(?P<word>{WORD})|(?P<punct>\S)")
BLANK = ("blank", "")
OPTION = ("option", "")


class QualificationError(ValueError):
    """A code-only source stop safe to report without printing native rows."""


def need(ok, code):
    if not ok:
        raise QualificationError(code)


def canonical(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def rank(domain, *parts):
    return digest(canonical([domain, *parts]))


def store(path, data):
    content = canonical(data)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(content)


def folded(s):
    return " ".join(normalize("NFKC", s).casefold().split())


def text_tokens(s):
    return tuple((m.lastgroup, m.group()) for m in TOKEN.finditer(s))


@dataclass(frozen=True)
class Visible:
    role: str
    ordinal: int
    qid: str
    sentence: str
    options: tuple
    explicit_group: str | None

    def coordinate(self):
        return self.role, self.ordinal


@dataclass(frozen=True)
class SourceKeys:
    sentence: str
    options: tuple
    skeleton: tuple | None
    contrast_window_tokens: tuple
    blank_index: int


def one_object(fields):
    keys = [key for key, _ in fields]
    need(len(keys) == len(set(keys)), "duplicate-json-field")
    return dict(fields)


def decode_source(data, role, spec, config):
    try:
        lines = data.decode("utf-8-sig", errors="strict").split("\n")
    except UnicodeDecodeError:
        raise QualificationError("invalid-native-utf8") from None
    if lines and lines[-1] == "":
        lines.pop()
    need(len(lines) == spec["rows"], "native-denominator-differs")
    required = set(config["required_native_fields"])
    allowed_group = config["official_group_field"]
    supplied_group = {allowed_group} if allowed_group else set()
    out = []
    for ordinal, line in enumerate(lines):
        try:
            row = json.loads(line, object_pairs_hook=one_object)
        except json.JSONDecodeError:
            raise QualificationError("invalid-native-jsonl") from None
        need(isinstance(row, dict) and required <= set(row) <= required | supplied_group, "unexpected-native-schema")
        need(type(row["answer"]) is str and row["answer"] in {"1", "2"}, "invalid-native-choice-label-shape")
        for field in ("qID", "sentence", "option1", "option2"):
            value = row[field]
            need(isinstance(value, str) and bool(folded(value)) and chr(0) not in value,
                 "invalid-native-visible-field")
        need("_" in row["sentence"], "native-blank-missing")
        group = row.get(allowed_group) if allowed_group else None
        need(group is None or (isinstance(group, str) and bool(group)), "invalid-official-group-identity")
        out.append(Visible(role, ordinal, row["qID"], row["sentence"], (row["option1"], row["option2"]), group))
    return out


def source_keys(row, skeleton_minimum):
    # Split the exact literal blank before normalizing. A normalized underscore
    # in ordinary content remains a literal punctuation token.
    left, right = row.sentence.split("_", 1)
    tokens = text_tokens(folded(left)) + (BLANK,) + text_tokens(folded(right))
    options = tuple(sorted(map(folded, row.options)))
    targets = sorted(set(map(text_tokens, options)), key=lambda ts: (-len(ts), ts))
    targets = [target for target in targets if target]
    delex = []
    i = 0
    while i < len(tokens):
        match = next((target for target in targets if tokens[i:i + len(target)] == target), None)
        if match is None:
            delex.append(tokens[i])
            i += 1
        else:
            delex.append(OPTION)
            i += len(match)
    skeleton = tuple(delex) if sum(tag == "word" for tag, _ in delex) >= skeleton_minimum else None
    words = tuple(t for t in tokens if t[0] == "word" or t == BLANK)
    return SourceKeys(folded(row.sentence), options, skeleton, words, words.index(BLANK))


def archive_inventory(z):
    entries = {}
    for meta in z.infolist():
        name = meta.filename
        path = PurePosixPath(name)
        need(name not in entries and not path.is_absolute() and ".." not in path.parts and "\\" not in name,
             "unknown-or-unsafe-member-name")
        need(not (meta.flag_bits & 1) and not stat.S_ISLNK(meta.external_attr >> 16),
             "encrypted-or-link-member")
        need(meta.file_size >= 0 and meta.compress_size >= 0 and (meta.compress_size > 0 or meta.file_size == 0),
             "invalid-member-sizes")
        entries[name] = {
            "bytes_compressed": meta.compress_size,
            "bytes_inflated": meta.file_size,
            "inflation_ratio": meta.file_size / meta.compress_size if meta.compress_size else None,
            "directory": meta.is_dir(),
        }
    return entries


def inspect_native(archive_bytes, cfg):
    records = {}
    read_receipts = {}
    used = {cfg["members"][r]["data"] for r in ROLES}
    try:
        with ZipFile(BytesIO(archive_bytes)) as z:
            entries = archive_inventory(z)
            need(used <= set(entries), "required-jsonl-missing")
            for role in ROLES:
                spec = cfg["members"][role]
                name = spec["data"]
                need(spec["scorer_labels"] in entries, "official-scorer-sidecar-missing")
                side = z.getinfo(spec["scorer_labels"])
                need(not side.is_dir() and 0 < side.file_size <= 100000, "invalid-sidecar-member-metadata")
                meta = z.getinfo(name)
                need(not meta.is_dir() and 0 < meta.file_size <= spec["inflated_byte_cap"]
                     and meta.compress_type in (ZIP_DEFLATED, ZIP_STORED), "invalid-native-member")
                with z.open(meta, "r") as stream:
                    native = stream.read(spec["inflated_byte_cap"] + 1)
                need(len(native) == meta.file_size, "native-inflated-size-differs")
                records[role] = decode_source(native, role, spec, cfg)
                read_receipts[role] = {
                    "member": name, "inflated_sha256": digest(native), "rows": len(records[role]),
                    "scorer_reserved_member": spec["scorer_labels"], "scorer_reserved_bytes": side.file_size,
                    "scorer_reserved_crc32": f"{side.CRC:08x}", "scorer_member_opened": False,
                }
    except (BadZipFile, RuntimeError, NotImplementedError):
        raise QualificationError("invalid-pinned-zip-members") from None
    need({item["member"] for item in read_receipts.values()} == used, "member-read-set-differs")
    return entries, read_receipts, records


def components(rows, keys, cfg):
    parent = list(range(len(rows)))
    size = [1] * len(rows)

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    index = defaultdict(list)
    qids = {}
    for i, (row, key) in enumerate(zip(rows, keys, strict=True)):
        pair = (key.sentence, key.options)
        need(qids.setdefault(row.qid, pair) == pair, "native-qid-maps-to-different-visible-content")
        for kind, value in (("sentence", key.sentence), ("unordered_options", key.options),
                            ("skeleton", key.skeleton), ("documented_group", row.explicit_group)):
            if value is not None:
                index[kind, value].append(i)
    bucket_counts = {
        kind: {"linked_key_buckets": 0, "cross_split_key_buckets": 0, "linked_rows_per_key_summed": 0}
        for kind in ("sentence", "unordered_options", "skeleton", "documented_group")
    }
    for (kind, _), members in index.items():
        if len(members) > 1:
            t = bucket_counts[kind]
            t["linked_key_buckets"] += 1
            t["linked_rows_per_key_summed"] += len(members)
            t["cross_split_key_buckets"] += len({rows[i].role for i in members}) == 2
            for i in members[1:]:
                union(members[0], i)
    partition = defaultdict(list)
    for i in range(len(rows)):
        partition[find(i)].append(i)
    groups = {}
    labels = {}
    for members in partition.values():
        identifier = rank(cfg["domains"]["component"], sorted(rows[i].coordinate() for i in members))
        groups[identifier] = members
        labels.update((i, identifier) for i in members)
    return groups, labels, bucket_counts


def select_roles(rows, groups, cfg):
    held = [i for i, row in enumerate(rows) if row.role == "held"]
    train_components = []
    for group_id, indices in groups.items():
        if all(rows[i].role == "calibration" for i in indices):
            representative = min(
                indices, key=lambda i: (rank(cfg["domains"]["calibration_in_component"], *rows[i].coordinate()), i)
            )
            train_components.append((rank(cfg["domains"]["calibration_component_rank"], group_id), representative))
    calibration = [i for _, i in sorted(train_components)[:cfg["calibration_components"]]]
    return {"calibration": calibration, "held": held}, len(train_components)


def visible_bucket(row, width):
    words = sum(len(folded(s).split()) for s in (row.sentence, *row.options))
    return words // width


def assign(selected, rows, cfg, role):
    buckets = defaultdict(list)
    for i in selected:
        buckets[visible_bucket(rows[i], cfg["visible_length_whitespace_bucket_width"])].append(i)
    domains = cfg["domains"]
    odd = sorted((bucket for bucket, members in buckets.items() if len(members) % 2),
                 key=lambda bucket: (rank(domains["orientation_odd_buckets"], role, bucket), bucket))
    extra_forward = set(odd[:len(odd) // 2])
    orders = {}
    balance = {}
    for bucket, members in sorted(buckets.items()):
        shuffled = sorted(members, key=lambda i: (rank(domains["orientation_rows"], *rows[i].coordinate()), i))
        n_forward = len(shuffled) // 2 + (bucket in extra_forward)
        for j, i in enumerate(shuffled):
            orders[i] = "forward" if j < n_forward else "mirror"
        balance[str(bucket)] = {"forward": n_forward, "mirror": len(shuffled) - n_forward}
    return orders, balance


def one_token_audit(keys, rows, selected_cal, labels, window):
    # At most one signature per true one-mismatch row pair. Identical rows at
    # the deleted position share the same variant and do not count as a pair.
    signatures = defaultdict(dict)
    for i, (key, row) in enumerate(zip(keys, rows, strict=True)):
        values, blank = key.contrast_window_tokens, key.blank_index
        for pos, value in enumerate(values):
            if abs(pos - blank) <= window:
                continue
            sig = blank, pos, values[:pos], values[pos + 1:]
            variants = signatures[sig]
            if value not in variants:
                variants[value] = Counter()
            part = "held" if row.role == "held" else "calibration"
            variants[value][part] += 1
            variants[value][part, labels[i]] += 1
            if i in selected_cal:
                variants[value]["selected_calibration"] += 1
    out = dict.fromkeys(("within_calibration_pool_pairs", "within_held_pairs", "cross_pool_pairs",
                         "cross_registered_distinct_components", "cross_selected_calibration_pairs"), 0)
    for variants in signatures.values():
        if len(variants) < 2:
            continue
        prev = Counter()
        for v in variants.values():
            train, held, selected = (v[name] for name in ("calibration", "held", "selected_calibration"))
            cross = train * prev["held"] + held * prev["calibration"]
            same = 0
            for part in v:
                if isinstance(part, tuple):
                    phase, label = part
                    other = "held" if phase == "calibration" else "calibration"
                    same += v[part] * prev[other, label]
            out["within_calibration_pool_pairs"] += train * prev["calibration"]
            out["within_held_pairs"] += held * prev["held"]
            out["cross_pool_pairs"] += cross
            out["cross_registered_distinct_components"] += cross - same
            out["cross_selected_calibration_pairs"] += selected * prev["held"] + held * prev["selected_calibration"]
            prev.update(v)
    return out


def qualification(records, cfg):
    rows = [row for role in ROLES for row in records[role]]
    keys = [source_keys(row, cfg["minimum_skeleton_lexical_words_after_delexicalization"]) for row in rows]
    groups, labels, links = components(rows, keys, cfg)
    selected, available = select_roles(rows, groups, cfg)
    held_labels = {labels[i] for i in selected["held"]}
    selected_cal_labels = {labels[i] for i in selected["calibration"]}
    need(held_labels.isdisjoint(selected_cal_labels), "inconsistent-cross-role-component")
    need(len(selected_cal_labels) == len(selected["calibration"]), "inconsistent-calibration-components")
    summaries = {}
    carriers = {}
    one_token = one_token_audit(keys, rows, set(selected["calibration"]), labels,
                                cfg["one_token_audit_window_each_side_of_blank"])
    gates = {
        "full_official_development": len(selected["held"]) == cfg["members"]["held"]["rows"],
        "minimum_held_components": len(held_labels) >= cfg["minimum_held_components"],
        "exact_calibration_components": len(selected_cal_labels) == cfg["calibration_components"],
    }
    for role in ROLES:
        indices = selected[role]
        orientation, balance = assign(indices, rows, cfg, role)
        n_forward = sum(x["forward"] for x in balance.values())
        n_mirror = len(indices) - n_forward
        need(abs(n_forward - n_mirror) <= 1 and all(abs(x["forward"] - x["mirror"]) <= 1 for x in balance.values()),
             "inconsistent-visible-length-orientation-balance")
        reader = []
        scorer = []
        for opaque_id, i in enumerate(indices):
            row = rows[i]
            order = orientation[i]
            reader.append({"id": opaque_id, "sentence": row.sentence, "options": list(row.options),
                           "fixed_one_pass_order": order})
            scorer.append({"id": opaque_id, "publisher_ordinal": row.ordinal, "publisher_qid": row.qid,
                           "component": labels[i], "fixed_one_pass_order": order})
        group_sizes = Counter(labels[i] for i in indices)
        summaries[role] = {
            "selected_rows": len(indices),
            "selected_components": len(group_sizes),
            "component_size_to_count": dict(sorted(Counter(group_sizes.values()).items())),
            "one_pass_by_visible_length_bucket": balance,
            "one_pass_order": {"forward": n_forward, "mirror": n_mirror},
            "literal_blank_count_histogram_source": dict(sorted(Counter(r.sentence.count("_") for r in records[role]).items())),
            "normalized_equal_options_rows_source": sum(folded(r.options[0]) == folded(r.options[1]) for r in records[role]),
            "unique_native_qids_source": len({r.qid for r in records[role]}),
        }
        carriers[role] = reader, scorer
    counts = Counter(tuple(sorted({rows[i].role for i in members})) for members in groups.values())
    return carriers, {
        "passed": all(gates.values()),
        "gates": gates,
        "source_counts": {role: len(records[role]) for role in ROLES},
        "component_counts": {
            "across_union": len(groups), "train_only": available,
            "held_only": counts[("held",)], "mixed": counts[ROLES],
            "train_rows_excluded_for_held_connection": sum(row.role == "calibration" and labels[i] in held_labels
                                                            for i, row in enumerate(rows)),
            "selected_role_component_overlap": len(held_labels & selected_cal_labels),
        },
        "source_roles": summaries,
        "native_group_field_used": cfg["official_group_field"],
        "near_replacement_audit": one_token,
        "group_link_counts": links,
    }


def transport_check(args, cfg):
    raw_receipt = args.transport.read_bytes()
    receipt = json.loads(raw_receipt)
    need(receipt["verified"] is True
         and receipt["source"] == cfg["source"]
         and receipt["registered_bytes"] == receipt["physical_bytes_read"] == cfg["archive_bytes"]
         and receipt["prospective_sha256"] == cfg["prospective_sha256"]
         and receipt["registered_sha256"] == receipt["observed_sha256"] == cfg["archive_sha256"]
         and receipt["data_member_reads"] == 0
         and receipt["head_attempts"] == receipt["get_attempts"] == 1
         and receipt["head_status"] == receipt["get_status"] == 200
         and receipt["head_length"] == receipt["get_length"] == str(cfg["archive_bytes"]), "invalid-official-transport-commitment")
    with args.archive.open("rb") as stream:
        archive = stream.read(cfg["max_physical_bytes"] + 1)
    need(len(archive) == cfg["archive_bytes"] and digest(archive) == cfg["archive_sha256"], "pinned-zip-bytes-differ")
    return archive, digest(raw_receipt)


def main(args):
    config_bytes = (HERE / "SOURCE_LOCK_E224.json").read_bytes()
    cfg = json.loads(config_bytes)
    prospective = digest((HERE / "PROSPECTIVE_E224.md").read_bytes())
    need(prospective == cfg["prospective_sha256"], "changed-prospective-protocol")
    fixture = (HERE / "generated-source-fixture.json").read_bytes()
    fixture_data = json.loads(fixture)
    need(fixture_data["all_checks_pass"] is True
         and fixture_data["qualifier_sha256"] == digest(Path(__file__).read_bytes())
         and fixture_data["source_lock_sha256"] == digest(config_bytes)
         and fixture_data["fixture_code_sha256"] == digest((HERE / "fixture_source_e224.py").read_bytes()),
         "no-matching-passed-generated-fixture")
    basis = {"prospective_sha256": prospective, "source_lock_sha256": digest(config_bytes),
             "source_protocol_sha256": digest((HERE / "SOURCE_PROTOCOL_E224.md").read_bytes()),
             "qualifier_sha256": digest(Path(__file__).read_bytes()), "fixture_sha256": digest(fixture)}
    archive, transport = transport_check(args, cfg)
    args.output.mkdir(mode=0o700)
    receipt = {"study": cfg["study"], "basis": basis, "transport_sha256": transport,
               "official_archive_sha256": cfg["archive_sha256"], "leaderboard_test_member_opened": False,
               "official_label_sidecars_opened": False, "native_inline_answers_schema_checked_only": True,
               "model_prompts_generated": 0, "model_outputs_opened_or_generated": 0, "network_requests": 0,
               "private_commitments": {}}
    try:
        try:
            with ZipFile(BytesIO(archive)) as z:
                receipt["archive_inventory"] = archive_inventory(z)
        except BadZipFile:
            raise QualificationError("invalid-pinned-zip") from None
        inventory, read, records = inspect_native(archive, cfg)
        need(inventory == receipt["archive_inventory"], "archive-inventory-readback-differs")
        receipt["member_reads"] = read
        carriers, counts = qualification(records, cfg)
    except QualificationError as err:
        receipt.update({"status": "stopped", "failure": str(err)})
        pin = store(args.output / "qualification.json", receipt)
        print(f"E224 registered source stop ({err}): {pin}")
        return 1
    receipt.update(counts)
    receipt["status"] = "qualified" if counts["passed"] else "stopped"
    if counts["passed"]:
        for role in ROLES:
            role_path = args.output / role
            role_path.mkdir(mode=0o700)
            reader = role_path / "reader-private"
            scorer = role_path / "scorer-private"
            reader.mkdir(mode=0o700)
            scorer.mkdir(mode=0o700)
            r, s = carriers[role]
            header = {"study": cfg["study"], "role": role, "rows": len(r)}
            receipt["private_commitments"][role] = {
                "blind_source_sha256": store(reader / "source.json", {**header, "records": r}),
                "scorer_join_sha256": store(scorer / "join.json", {**header, "records": s}),
            }
    pin = store(args.output / "qualification.json", receipt)
    print(f"E224 {receipt['status']} source qualification: {pin}")
    return int(not counts["passed"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--transport", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    raise SystemExit(main(p.parse_args()))
