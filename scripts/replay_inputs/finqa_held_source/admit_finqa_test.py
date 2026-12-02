"""Authenticate the official FinQA test object and qualify exact unseen components."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import stat

import admit_finqa_dev as core

HERE = Path(__file__).resolve().parent
PROTOCOL = "cfa4860fcf82b4359ca3028263844b2718ef588ca27844103d42cb5b73c83dc8"
SCOPE = "kam-finqa-official-test-e429-v1"
TRAIN_SAFE = "570a1776d484138ecbe15f2635eadc11184f254a106931eefac8f1269767b4c3"
DEV_SAFE = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
CAPTURE = "f0c523049c4d5dbb5e171a69ca74cec768d4c05c475317d1cc3a83fee78dd258"
BODY = "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"
ROLE = {"rows":1147, "bytes":14395143, "git_blob_sha1":"59958c7c3bb3b21f4dff6bc912a0fe0ae710aee0"}
REGISTRY = ("id", "report", "inventory", "question")
EARLIER = {"fit", "tuning", "dev"}
MIN_TEST = (300, 80)
MIN_TWIN = (48, 35)


def authenticated_lines(directory, pin, name, count):
    receipt = directory / "source.safe.json"
    core.require(core.sha256(receipt.read_bytes()) == pin, "earlier-role-receipt-differs")
    expected = core.decode(receipt.read_bytes())["artifacts"][name]
    path = directory / "owner-private" / name
    info = path.stat(follow_symlinks=False)
    raw = path.read_bytes()
    core.require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                 and core.sha256(raw) == expected, "earlier-role-group-ledger-differs")
    records = [core.decode(line) for line in raw.splitlines()]
    core.require(len(records) == count, "earlier-role-count-differs")
    return records


def ledger_pairs(train, dev, items):
    train_labels = Counter()
    vertices = []
    for ordinal, row in enumerate(train):
        role = row["assignment"]
        core.require(row["source_ordinal"] == ordinal and type(role) is str
                     and (role in ("fit","tuning") or role.startswith("excluded-")),
                     "train-ordinal-or-assignment")
        train_labels[role] += 1
        vertices.append((role, (row["author_id"], row["report"], row["normalized_pool_sha256"],
                               row["normalized_question_sha256"])))
    core.require(train_labels["fit"] == 3021 and train_labels["tuning"] == 449,
                 "actual model exposure denominator")
    for ordinal, row in enumerate(dev):
        core.require(row["ordinal"] == ordinal, "dev-ordinal-differs")
        keys = (row["author_id"], row["report"], row["normalized_candidate_pool_sha256"],
                row["normalized_question_sha256"])
        vertices.append(("dev", keys))
    for ordinal, row in enumerate(items):
        core.require(row.ordinal == ordinal, "test-ordinal-differs")
        vertices.append(("test", (row.author_id, row.report, row.normalized_pool_sha, row.question_sha)))
    return vertices


def graph(vertices):
    leaders = {}
    edges = [[] for _ in vertices]
    p = list(range(len(vertices)))

    def follow(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    for i, (role, values) in enumerate(vertices):
        core.require(len(values) == len(REGISTRY) and all(type(v) is str and v for v in values),
                     "group relation is not a nonempty stable key")
        for relation, key in zip(REGISTRY, values, strict=True):
            first = leaders.setdefault((relation, key), i)
            if first == i:
                continue
            edges[first].append(i)
            edges[i].append(first)
            a, b = follow(i), follow(first)
            p[max(a, b)] = min(a, b)
    from_walk = [-1] * len(vertices)
    for first in range(len(vertices)):
        if from_walk[first] >= 0:
            continue
        from_walk[first] = first
        fifo = deque([first])
        while fifo:
            for j in edges[fifo.popleft()]:
                if from_walk[j] == -1:
                    from_walk[j] = first
                    fifo.append(j)
    by_union = [follow(i) for i in range(len(p))]
    core.require(from_walk == by_union, "independent-component-partitions-differ")
    return by_union


def scope(vertices):
    all_sources = graph(vertices)
    all_cut = next(i for i, (role, _) in enumerate(vertices) if role == "test")
    any_train_or_dev = set(all_sources[:all_cut])
    strict = [i - all_cut for i in range(all_cut, len(vertices)) if all_sources[i] not in any_train_or_dev]

    vertices = [(role, keys) for role, keys in vertices if role in EARLIER or role == "test"]
    assigned = graph(vertices)
    start = next(i for i, (role, _) in enumerate(vertices) if role == "test")
    modeled = set(assigned[:start])
    targets = [i - start for i in range(start, len(vertices)) if assigned[i] not in modeled]
    total = [*assigned[start:]]
    strict_components = {all_sources[all_cut + i] for i in strict}
    roles = defaultdict(set)
    previous = defaultdict(set)
    for (role, keys), key in zip(vertices, assigned, strict=True):
        roles[key].add(role)
        if role in EARLIER:
            for field, value in zip(REGISTRY, keys, strict=True):
                previous[field].add(value)
    direct = {field: sum(v[1][j] in previous[field] for v in vertices[start:])
              for j, field in enumerate(REGISTRY)}
    group_status = {"test_with_prior_fit": len({g for g in total if "fit" in roles[g]}),
                    "test_with_prior_tuning": len({g for g in total if "tuning" in roles[g]}),
                    "test_with_assessed_dev": len({g for g in total if "dev" in roles[g]})}
    report = {
        "official_test_questions": len(total),
        "official_report_components": len(set(total)),
        "primary_unseen_questions": len(targets),
        "primary_unseen_components": len({total[i] for i in targets}),
        "strict_all_original_train_unseen_questions": len(strict),
        "strict_all_original_train_unseen_components": len(strict_components),
        "direct_test_row_overlap_by_key": direct,
        "test_components_with_prior_role": group_status,
        "unseen_population_determined_without_test_labels": True,
        "independent_graph_walk_replay": True,
    }
    report["official_primary_source_floor_pass"] = (len(targets) >= MIN_TEST[0]
           and report["primary_unseen_components"] >= MIN_TEST[1])
    return total, targets, strict, report


def admit(args):
    core.require(core.sha256((HERE / "PROSPECTIVE_FINQA_TEST.md").read_bytes()) == PROTOCOL,
                 "test source prospect pin differs")
    authority = args.capture / "test-acquisition.safe.json"
    core.require(core.sha256(authority.read_bytes()) == CAPTURE, "test acquisition receipt differs")
    raw = core.open_owner_source(args.capture / "test-source.private.json", ROLE, BODY)
    source, data = core.make_items(raw, ROLE["rows"])
    blind = b"".join(core.encode({"ordinal": x.ordinal, **x.carrier}) for x in data)
    train = authenticated_lines(args.train_projection, TRAIN_SAFE, "owner-train-group-index.jsonl", 6251)
    dev = authenticated_lines(args.dev_projection, DEV_SAFE, "owner-group-index.jsonl", 883)
    groups, chosen, stricter, exposure = scope(ledger_pairs(train, dev, data))
    checks = Counter()
    for row, x in zip(source, data, strict=True):
        try:
            core.gold_addresses(x, row["qa"])
        except core.Stop as error:
            checks[str(error)] += 1
    receipt = {
        "study":SCOPE, "source_role":"official-test", "protocol_sha256":PROTOCOL,
        "acquisition_sha256":CAPTURE, "source_sha256":BODY,
        "source_blob_git_sha1":ROLE["git_blob_sha1"], "source_rows":ROLE["rows"],
        "source_blind_wire_sha256":core.sha256(blind), "exposure_audit":exposure,
        "fit_and_tuning_parent_sha256":TRAIN_SAFE, "assessed_dev_parent_sha256":DEV_SAFE,
        "any_model_checkpoints_scores_or_predictions_opened":False,
        "source_ordinal_invalid_evidence_count":sum(checks.values()), "source_error_codes":dict(checks),
    }
    if checks:
        receipt.update(status="stopped_before_output_bad_test_source_identity",private_wires_written=False)
        core.owner_output(args.output, receipt, {})
        print(core.sha256(core.encode(receipt)))
        return

    old_lock = core.load_lock()
    files, full = core.materialize(raw, ROLE, old_lock["paired_source"])
    core.require(files["blind-wire.jsonl"] == blind, "test names or candidate bytes changed after supports opened")
    full_gold = [core.decode(line) for line in files["owner-grade-key.jsonl"].splitlines()]
    clean_data = [data[i] for i in chosen]
    clean_gold = [full_gold[i] for i in chosen]
    twin_rules = old_lock["paired_source"] | {
        "minimum_structural_pairs":MIN_TWIN[0],"minimum_report_components":MIN_TWIN[1]}
    twins, twin_census = core.structural_twins(clean_data, clean_gold, groups, twin_rules)
    exposure["qualified_unseen_twins"] = twin_census
    owner_membership = {
        "original_test_ordinals_for_primary":chosen, "original_test_ordinals_stricter":stricter,
        "origin_component_by_test_ordinal":groups, "unseen_structural_twins_original_ordinals":twins,
        "blind_wire_sha256":core.sha256(blind),
    }
    files["source-exposure-membership.private.json"] = core.encode(owner_membership)
    receipt.update(status="official_test_source_qualified",
                   private_wires_written=True, full_native_census=full,
                   primary_three_slot_unreachable_count=sum(len(g["gold_ordinals"]) > 3 for g in clean_gold),
                   artifacts={name:core.sha256(blob) for name,blob in files.items()})
    core.owner_output(args.output, receipt, files)
    print(core.sha256(core.encode(receipt)))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for option in ("capture","train-projection","dev-projection","output"):
        parser.add_argument("--"+option,type=Path,required=True)
    admit(parser.parse_args())
