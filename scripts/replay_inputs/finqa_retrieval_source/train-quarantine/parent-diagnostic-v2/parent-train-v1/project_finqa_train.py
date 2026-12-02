"""FinQA owner-local train-only role projection and new cross-role graph audit."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import unicodedata

HERE = Path(__file__).resolve().parent
PARENT_MANIFEST_SHA = "cc49813d8c1193c6624fae305608b0360b06803d3a367c9e09c1cb2e74585d37"
PROTOCOL_SHA = "174251712a87b0103468edaaaa04d06c9c772451b4562b2125c39b248bafac8a"
DEV_SHA = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
TRAIN = {"name": "official-training", "path": "dataset/train.json", "rows": 6251,
         "bytes": 78_216_616, "git_blob_sha1": "a6c2c5a60f9abe3fba5a793cc4d9e1dee2e09209"}
DEV = {"name": "official-development", "path": "dataset/dev.json", "rows": 883,
       "bytes": 10_954_658, "git_blob_sha1": "970f239f591c782b17df420c0d343b780737f3da"}
STUDY = "kam-finqa-native-retrieval-train-exclusion-v1"
SPLIT_TAG = "finqa-fit-tune-v1/420037"
HEX = re.compile(r"[a-f0-9]{64}\Z")
RELATIONS = ("author_id", "report", "exact_inventory", "normalized_inventory", "normalized_question")
NO_QUESTION = RELATIONS[:-1]
INDEX = {"ordinal", "author_id", "company", "report", "page", "component", "candidate_ids",
         "candidate_pool_sha256", "normalized_candidate_pool_sha256", "normalized_question_sha256"}


class Stop(ValueError):
    """Owner-safe stage rejection code."""


def need(ok, code):
    if not ok:
        raise Stop(code)


def digest(data):
    return sha256(data).hexdigest()


def require_pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def load_parent(folder=HERE / "parent-dev"):
    folder = folder.resolve()
    manifest = folder / "FINQA_SOURCE_STAGE.sha256"
    raw = manifest.read_bytes()
    need(not manifest.is_symlink() and digest(raw) == PARENT_MANIFEST_SHA, "parent-dev-manifest-pin")
    selected = {}
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split(maxsplit=1)
        child = folder / name
        need(require_pin(pin) and Path(name).name == name and name not in selected
             and child.is_file() and not child.is_symlink() and digest(child.read_bytes()) == pin,
             "parent-dev-source-file-pin")
        selected[name] = pin
    need(set(selected) == {"FINQA_PROSPECT.md", "SOURCE_LOCK.json", "admit_finqa_dev.py",
                          "fixture_finqa_dev.py", "generated-source.safe.json", "HANDOFF.md"},
         "parent-dev-source-member-set")
    need(digest((HERE / "TRAIN_PROTOCOL.md").read_bytes()) == PROTOCOL_SHA, "train-protocol-pin")
    spec = spec_from_file_location("_finqa_frozen_owner_dev", folder / "admit_finqa_dev.py")
    need(spec is not None and spec.loader is not None, "parent-dev-import")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    lock = module.load_lock()
    need(lock["allowed_role"] == DEV
         and lock["future_fit_role"] == {**TRAIN, "opened_by_this_stage": False}, "author-split-source-pin")
    return module


def private_folder(path):
    attrs = path.lstat()
    need(stat.S_ISDIR(attrs.st_mode) and stat.S_IMODE(attrs.st_mode) == 0o700
         and attrs.st_uid == os.geteuid() and path == path.resolve(), "owner-folder-mode")


def private_artifact(path, expected, maximum):
    need(require_pin(expected), "owner-expected-digest")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        attrs = os.fstat(file.fileno())
        need(stat.S_ISREG(attrs.st_mode) and attrs.st_uid == os.geteuid()
             and stat.S_IMODE(attrs.st_mode) == 0o600 and 0 < attrs.st_size <= maximum,
             "owner-parent-file-custody")
        raw = file.read(attrs.st_size + 1)
    need(len(raw) == attrs.st_size and digest(raw) == expected, "owner-parent-artifact-pin")
    return raw


def canonical_document(core, raw):
    record = core.decode(raw)
    need(core.encode(record) == raw, "owner-parent-json-not-canonical")
    return record


def canonical_lines(core, raw, count, name):
    source = raw.split(b"\n")
    need(len(source) == count + 1 and source[-1] == b"" and all(source[:-1]), name + "-denominator")
    return [canonical_document(core, line + b"\n") for line in source[:-1]]


def independent_normalized(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).casefold()).strip()


def independent_author_id(value):
    raw = value.split("/") if type(value) is str else []
    need(len(raw) == 3, "result-author-id-shape")
    company, year, page = raw
    prefix, sep, sequence = page.rpartition(".pdf-")
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", company) is not None
         and re.fullmatch(r"[0-9]{4}", year) is not None and sep == ".pdf-"
         and re.fullmatch(r"page_[0-9]{1,8}", prefix) is not None
         and re.fullmatch(r"[0-9]{1,8}", sequence) is not None,
         "result-author-id-shape")
    return company, f"{company}/{year}", f"{company}/{year}/{prefix}.pdf"


def independent_fingerprints(question, candidates):
    """Derive author ordinal IDs and both inventories independently of the source renderer."""
    need(type(question) is str and bool(question.strip()) and type(candidates) is list and bool(candidates),
         "candidate-reference-shape")
    phase = {"pre": 0, "post": 1, "table": 2}
    previous = -1
    text_index, table_index = 0, 0
    authoritative, surface, canon = [], [], []
    field_names = ("corner", "columns", "row_label", "cells")
    for i, row in enumerate(candidates):
        need(type(row) is dict and type(row.get("ordinal")) is int and row["ordinal"] == i
             and row.get("zone") in phase, "candidate-reference-ordinal")
        zone = row["zone"]
        need(phase[zone] >= previous, "candidate-reference-order")
        previous = phase[zone]
        base = {"ordinal": i, "kind": row.get("kind"), "zone": zone}
        if zone == "table":
            need(set(row) == set(base) | set(field_names) | {"author_text"} and row["kind"] == "table",
                 "candidate-reference-table-schema")
            need(all(type(row[name]) is str for name in ("corner", "row_label", "author_text"))
                 and all(type(row[name]) is list and all(type(v) is str for v in row[name])
                         for name in ("columns", "cells")), "candidate-reference-table-types")
            literal = row["corner"] + " " if row["corner"] else ""
            for column, cell in zip(row["columns"], row["cells"]):
                literal += f"the {row['row_label']} of {column} is {cell} ; "
            need(re.sub(r" +", " ", literal).strip() == row["author_text"],
                 "candidate-reference-table-render")
            if table_index == 0:
                header = row["corner"], row["columns"]
                need(row["corner"] == row["row_label"] and row["columns"] == row["cells"],
                     "candidate-reference-header")
            need(header == (row["corner"], row["columns"]), "candidate-reference-consistent-header")
            authoritative.append(f"table_{table_index}")
            table_index += 1
            base.update({name: row[name] for name in field_names})
        else:
            need(set(row) == set(base) | {"text"} and row["kind"] == "text" and type(row["text"]) is str,
                 "candidate-reference-sentence")
            base["text"] = row["text"]
            authoritative.append(f"text_{text_index}")
            text_index += 1
        surface.append(base)
        canon.append({key: [independent_normalized(x) for x in val] if type(val) is list
                      else independent_normalized(val) if type(val) is str else val
                      for key, val in base.items()})
    need(table_index >= 1, "candidate-reference-empty-table")

    def packed(value):
        return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                           allow_nan=False) + "\n").encode("ascii")

    return tuple(authoritative), digest(packed(surface)), digest(packed(canon)), digest(
        packed(independent_normalized(question)))


@dataclass(frozen=True)
class Row:
    ordinal: int
    author_id: str
    company: str
    report: str
    page: str
    exact_inventory: str
    normalized_inventory: str
    normalized_question: str


def frozen_dev(core, folder, expected=DEV_SHA, question_count=DEV["rows"]):
    private_folder(folder)
    safe = canonical_document(core, private_artifact(folder / "source.safe.json", expected, 32_768))
    need(safe["status"] == "complete_development_source_projection" and safe["source_role"] == DEV["name"]
         and safe["test_opened"] is False and safe["train_opened"] is False
         and safe["prediction_opened"] is False and safe["census"]["questions"] == question_count,
         "frozen-dev-scope")
    outputs = folder / "owner-private"
    private_folder(outputs)
    member = safe["artifacts"]
    # Do not enumerate unrelated paths in this folder.
    wire = canonical_lines(core, private_artifact(outputs / "blind-wire.jsonl", member["blind-wire.jsonl"],
                                                  128 * 1024**2), question_count, "dev-wire")
    rows = canonical_lines(core, private_artifact(outputs / "owner-group-index.jsonl",
                                                  member["owner-group-index.jsonl"], 4 * 1024**2),
                          question_count, "dev-index")
    items, groups, seen = [], [], set()
    for i, (entry, join) in enumerate(zip(wire, rows, strict=True)):
        need(type(entry) is dict and set(entry) == {"ordinal", "question", "candidates"}
             and type(entry["ordinal"]) is int and entry["ordinal"] == i
             and type(join) is dict and set(join) == INDEX and type(join["ordinal"]) is int
             and join["ordinal"] == i and type(join["component"]) is int, "frozen-dev-row")
        name = join["author_id"]
        company, report, page = independent_author_id(name)
        authority, exact, normalized, q = independent_fingerprints(entry["question"], entry["candidates"])
        need(name not in seen and (company, report, page) == tuple(join[tag] for tag in ("company", "report", "page"))
             and list(authority) == join["candidate_ids"] and exact == join["candidate_pool_sha256"]
             and normalized == join["normalized_candidate_pool_sha256"] and q == join["normalized_question_sha256"],
             "frozen-dev-independent-identity")
        seen.add(name)
        items.append(Row(i, name, company, report, page, exact, normalized, q))
        groups.append(join["component"])
    reconstructed = reference_partition(items, ("report", "normalized_inventory"))
    remap = {}
    expected_groups = [remap.setdefault(i, len(remap)) for i in reconstructed]
    need(groups == expected_groups and len(remap) == safe["census"]["groups"]["strict_report_components"],
         "frozen-dev-original-components")
    return items, len(remap)


def independently_checked_train(core, raw, role=TRAIN):
    source, items = core.make_items(raw, role["rows"])
    scope = []
    for item in items:
        primary = (item.company, item.report, item.page)
        independent = independent_author_id(item.author_id)
        ids, exact, normalized, question = independent_fingerprints(item.carrier["question"],
                                                                   item.carrier["candidates"])
        need(primary == independent and (ids, exact, normalized, question) ==
             (item.candidate_ids, item.pool_sha, item.normalized_pool_sha, item.question_sha),
             "train-independent-source-row")
        need(all(not v.strip() for row in item.matrix for v in row[len(item.matrix[0]):]),
             "unmatched-train-table-cell")
        scope.append(Row(item.ordinal, item.author_id, *primary, exact, normalized, question))
    return source, items, scope


def union_partition(rows, relations):
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for relation in relations:
            key = (relation, getattr(row, relation))
            low, high = sorted((root(i), root(seen.setdefault(key, i))))
            parent[high] = low
    return [root(i) for i in range(len(rows))]


def reference_partition(rows, relations):
    by_value = defaultdict(list)
    row_keys = []
    for i, row in enumerate(rows):
        keys = [(rel, getattr(row, rel)) for rel in relations]
        row_keys.append(keys)
        for key in keys:
            by_value[key].append(i)
    partition = [None] * len(rows)
    walked = set()
    for index in range(len(rows)):
        if partition[index] is not None:
            continue
        partition[index] = index
        todo = deque([index])
        while todo:
            fresh = todo.popleft()
            for key in row_keys[fresh]:
                if key in walked:
                    continue
                walked.add(key)
                for other in by_value[key]:
                    if partition[other] is None:
                        partition[other] = index
                        todo.append(other)
    return partition


def audit_graph(dev, train):
    rows = [*dev, *train]
    full = union_partition(rows, RELATIONS)
    reduced = union_partition(rows, NO_QUESTION)
    need(full == reference_partition(rows, RELATIONS)
         and reduced == reference_partition(rows, NO_QUESTION), "independent-cross-object-partition")
    ndev = len(dev)
    dev_roots, old_roots = set(full[:ndev]), set(reduced[:ndev])
    hits = {i for i, root in enumerate(full[ndev:]) if root in dev_roots}
    old_hits = {i for i, root in enumerate(reduced[ndev:]) if root in old_roots}
    need(old_hits <= hits, "cross-object-exclusion-monotonicity")
    counts = {}
    for relation in (*RELATIONS, "page", "company"):
        before, after = Counter(getattr(row, relation) for row in dev), Counter(getattr(row, relation) for row in train)
        shared = before.keys() & after.keys()
        counts[relation] = {"shared_unique_keys": len(shared),
                            "train_rows_with_direct_match": sum(after[k] for k in shared),
                            "dev_rows_with_direct_match": sum(before[k] for k in shared)}
    return full[ndev:], hits, {
        "direct_overlap_by_type": counts,
        "full_transitive_train_rows_excluded": len(hits),
        "report_inventory_sensitivity_train_rows_excluded": len(old_hits),
        "additional_excluded_with_normalized_question_edges": len(hits - old_hits),
        "excluded_train_components": len({full[ndev + i] for i in hits}),
        "joint_graph_components": len(set(full)),
        "joint_graph_components_containing_dev": len(dev_roots),
        "independent_partition_replay": True,
    }


def split_components(core, train, assigned_groups, excluded):
    members = defaultdict(list)
    for i, group in enumerate(assigned_groups):
        members[group].append(i)
    role_of, group_pins = {}, {}
    for group, indices in members.items():
        flags = {index in excluded for index in indices}
        need(len(flags) == 1, "partial-component-exclusion")
        payload = core.encode([SPLIT_TAG, sorted(train[i].author_id for i in indices)])
        hashed = sha256(payload).digest()
        group_pins[group] = hashed.hex()
        if flags == {True}:
            role_of[group] = "excluded-dev-overlap"
        else:
            role_of[group] = "tuning" if int.from_bytes(hashed[:8], "big") % 5 == 0 else "fit"
    roles = [role_of[g] for g in assigned_groups]
    observed = Counter(roles)
    need(observed["fit"] > 0 and observed["tuning"] > 0, "empty-deterministic-fit-or-tuning")
    scope = [set(train[i].report for i, value in enumerate(roles) if value == role) for role in ("fit", "tuning")]
    need(not scope[0].intersection(scope[1]), "report-crossed-fit-tuning")
    return roles, group_pins


def role_files(core, source, items, train, assigned_groups, split, group_pins):
    records = []
    wire = {"fit": [], "tuning": []}
    key = {"fit": [], "tuning": []}
    for row, item, original, role, group in zip(train, items, source, split, assigned_groups, strict=True):
        ordinal = len(wire[role]) if role in wire else None
        records.append({"source_ordinal": row.ordinal, "author_id": row.author_id,
                        "company": row.company, "report": row.report, "page": row.page,
                        "pool_sha256": row.exact_inventory, "normalized_pool_sha256": row.normalized_inventory,
                        "normalized_question_sha256": row.normalized_question, "assignment": role,
                        "role_ordinal": ordinal, "component_sha256": group_pins[group]})
        if role in wire:
            wire[role].append(core.encode({"ordinal": ordinal, **item.carrier}))
            key[role].append(core.encode({"ordinal": ordinal, "support_ordinals":
                                          list(core.gold_addresses(item, original["qa"]))}))
    result = {"owner-train-group-index.jsonl": b"".join(core.encode(row) for row in records)}
    for name in wire:
        result[f"{name}-blind-wire.jsonl"] = b"".join(wire[name])
        result[f"{name}-support-key.jsonl"] = b"".join(key[name])
    return result


def store_owner(core, destination, safe, private):
    need(destination.is_absolute() and destination.parent == destination.parent.resolve()
         and destination.parent.is_dir() and not destination.exists() and not destination.is_symlink(),
         "fresh-train-owner-output")
    work = Path(tempfile.mkdtemp(prefix=".finqa-train-", dir=destination.parent))
    try:
        core.write_exclusive(work / "source.safe.json", core.encode(safe))
        if private:
            folder = work / "owner-private"
            folder.mkdir(mode=0o700)
            for name, bytes_ in private.items():
                core.write_exclusive(folder / name, bytes_)
        need(not destination.exists() and not destination.is_symlink(), "fresh-train-owner-output")
        work.rename(destination)
    finally:
        if work.exists():
            shutil.rmtree(work)


def projected(core, dev, dev_group_count, raw, event=TRAIN):
    source, items, train = independently_checked_train(core, raw, event)
    assigned, excluded, overlap = audit_graph(dev, train)
    split, group_pins = split_components(core, train, assigned, excluded)
    separation = {}
    roles = {name: [row for row, role in zip(train, split, strict=True) if role == name]
             for name in ("fit", "tuning")}
    for relation in RELATIONS:
        dkeys = {getattr(row, relation) for row in dev}
        fit_keys = {getattr(row, relation) for row in roles["fit"]}
        tuning_keys = {getattr(row, relation) for row in roles["tuning"]}
        residual = {"dev_fit": len(dkeys & fit_keys), "dev_tuning": len(dkeys & tuning_keys),
                    "fit_tuning": len(fit_keys & tuning_keys)}
        need(not any(residual.values()), "residual-cross-role-edge")
        separation[relation] = residual
    files = role_files(core, source, items, train, assigned, split, group_pins)
    scopes = {}
    for choice in ("fit", "tuning", "excluded-dev-overlap"):
        ordinals = [i for i, role in enumerate(split) if role == choice]
        scopes[choice] = {"questions": len(ordinals),
                          "reports": len({train[i].report for i in ordinals}),
                          "companies": len({train[i].company for i in ordinals}),
                          "components": len({assigned[i] for i in ordinals})}
    return files, {"native_train_rows": len(train), "frozen_native_dev_rows": len(dev),
                   "unchanged_original_dev_components": dev_group_count,
                   "complete_train_ordinal_accounting": sum(row["questions"] for row in scopes.values()) == len(train),
                   "separate_fit_and_tuning_report_parents": True, "split_tag": SPLIT_TAG,
                   "role_counts": scopes, "train_dev_overlap": overlap,
                   "residual_cross_role_keys_by_type": separation}


def run(args):
    core = load_parent()
    dev, groups = frozen_dev(core, args.dev_projection)
    raw = core.open_owner_source(args.train_input, TRAIN, args.train_capture_sha256)
    common = {"study": STUDY, "protocol_sha256": PROTOCOL_SHA, "parent_dev_stage_sha256": PARENT_MANIFEST_SHA,
              "frozen_dev_source_safe_sha256": DEV_SHA, "train_role": TRAIN["name"],
              "train_slice_git_blob_sha1": TRAIN["git_blob_sha1"], "train_object_bytes": len(raw),
              "train_capture_sha256": digest(raw), "projector_sha256": digest(Path(__file__).read_bytes()),
              "frozen_dev_rewritten": False, "frozen_dev_gold_opened": False, "native_predictions_opened": False,
              "test_opened": False}
    try:
        files, census = projected(core, dev, groups, raw, TRAIN)
    except (Stop, core.Stop) as error:
        safe = common | {"status": "stopped_before_train_projection", "private_wires_written": False,
                         "stop": str(error)}
        store_owner(core, args.output, safe, {})
    else:
        safe = common | {"status": "train_roles_verified", "private_wires_written": True,
                         "census": census, "artifacts": {name: digest(data) for name, data in files.items()}}
        store_owner(core, args.output, safe, files)
    return core, safe


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dev-projection", "train-input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-capture-sha256", required=True)
    try:
        core, safe = run(parser.parse_args())
    except (Stop, OSError, TypeError, ValueError, KeyError):
        raise SystemExit("owner-train-source-or-artifact-admission-stopped") from None
    print(core.encode({"status": safe["status"], "source_safe_sha256": digest(core.encode(safe))}).decode(), end="")
    if safe["status"] != "train_roles_verified":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
