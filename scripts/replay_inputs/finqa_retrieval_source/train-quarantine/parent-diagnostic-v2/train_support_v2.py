"""Independent count-only FinQA diagnosis and bounded whole-component train quarantine."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
V1_SHA = "6faf443769966d92b5e84c4c2b569dd77481ffba83464e1589e93a8c94026f8a"
V1_STOP_SHA = "d60b0bca0d9e5b78fc5bb01dff78ade659fd09d6f50af523026a4fcc5bb1c333"
PROTOCOL = "c6fa5c285a0408e941e3f38eaaeeac6d58a9307dac6fea04921202142693f37d"
TRAIN_CAPTURE = "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6"
STUDY = "kam-finqa-native-retrieval-train-quarantine-v2"
PERMITTED = {"table_index_outside_inventory", "text_index_outside_inventory"}
DIRECT_CAP, ADDED_CAP = 62, 187
MAX_SUFFIX_DIGITS = 7


class Stop(ValueError):
    """Unlabelled failure code safe for an owner receipt."""


def need(ok, why):
    if not ok:
        raise Stop(why)


def digest(raw):
    return sha256(raw).hexdigest()


def load_v1():
    root = HERE / "parent-train-v1"
    manifest = root / "FINQA_TRAIN_STAGE.sha256"
    data = manifest.read_bytes()
    need(digest(data) == V1_SHA and digest((HERE / "REPAIR_PROTOCOL.md").read_bytes()) == PROTOCOL,
         "immutable-parent-or-protocol-pin")
    for line in data.decode("ascii").splitlines():
        pin, path = line.split(maxsplit=1)
        child = root / path
        need(child.resolve().is_relative_to(root) and not child.is_symlink()
             and digest(child.read_bytes()) == pin, "immutable-parent-file-pin")
    spec = spec_from_file_location("_finqa_frozen_train_v1", root / "project_finqa_train.py")
    need(spec is not None and spec.loader is not None, "immutable-parent-import")
    v1 = module_from_spec(spec)
    sys.modules[spec.name] = v1
    spec.loader.exec_module(v1)
    return v1, v1.load_parent()


def support_reasons(item, qa):
    labels = qa.get("gold_inds")
    bad = Counter()
    if "gold_inds" not in qa:
        return Counter({"missing_support_map": 1})
    if type(labels) is not dict:
        return Counter({"wrong_support_map_type": 1})
    if not labels:
        return Counter({"empty_support_map": 1})
    counts = Counter(c["kind"] for c in item.carrier["candidates"])
    for tag, payload in labels.items():
        kind, delimiter, suffix = tag.partition("_")
        if kind not in ("text", "table"):
            bad["unsupported_support_kind"] += 1
        elif (delimiter != "_" or len(suffix) > MAX_SUFFIX_DIGITS
              or re.fullmatch(r"0|[1-9][0-9]*", suffix) is None):
            bad["invalid_support_id_syntax"] += 1
        elif int(suffix) >= counts[kind]:
            bad[f"{kind}_index_outside_inventory"] += 1
        if type(payload) is not str:
            bad["wrong_support_payload_type"] += 1
    return bad


def diagnosed(v1, core, dev, raw, event):
    source, items, train = v1.independently_checked_train(core, raw, event)
    direct, counts, bad_entries = set(), Counter(), Counter()
    for ordinal, (item, row) in enumerate(zip(items, source, strict=True)):
        reasons = support_reasons(item, row["qa"])
        try:
            core.gold_addresses(item, row["qa"])
        except core.Stop:
            inherited_rejects = True
        else:
            inherited_rejects = False
        need(bool(reasons) == inherited_rejects, "independent-support-validator-disagreement")
        if reasons:
            direct.add(ordinal)
            counts.update(reasons.keys())
            bad_entries.update(reasons)

    groups, dev_excluded, source_overlap = v1.audit_graph(dev, train)
    roots = {groups[i] for i in direct}
    quarantine = {i for i, group in enumerate(groups) if group in roots}
    independent = v1.reference_partition([*dev, *train], v1.RELATIONS)
    dev_n = len(dev)
    independent_roots = {independent[dev_n + i] for i in direct}
    need(quarantine == {i for i, group in enumerate(independent[dev_n:]) if group in independent_roots}
         and quarantine | dev_excluded == {
             i for i, group in enumerate(independent[dev_n:])
             if group in independent_roots or group in set(independent[:dev_n])
         }, "independent-quarantine-partition")
    added = quarantine - dev_excluded
    unsupported = set(counts) - PERMITTED
    eligible = bool(direct) and len(direct) <= DIRECT_CAP and len(added) <= ADDED_CAP and not unsupported
    safe = {
        "train_source_rows": len(train),
        "dev_source_rows": len(dev),
        "direct_malformed_rows": len(direct),
        "malformed_rows_by_reason": dict(counts),
        "invalid_entries_by_reason": dict(bad_entries),
        "unsupported_reason_types": len(unsupported),
        "direct_malformed_rows_already_excluded_for_overlap": len(direct & dev_excluded),
        "affected_train_components": len(roots),
        "affected_train_rows_including_already_excluded": len(quarantine),
        "affected_train_rows_already_excluded_for_overlap": len(quarantine & dev_excluded),
        "added_excluded_train_rows": len(added),
        "joint_excluded_train_rows": len(quarantine | dev_excluded),
        "eligible_for_whole_component_quarantine": eligible,
        "limits": {"direct_malformed_rows": DIRECT_CAP, "added_excluded_train_rows": ADDED_CAP},
        "support_validator_replay": True,
        "two_graph_methods_replayed_exactly": True,
        "prior_overlap": source_overlap,
    }
    return source, items, train, groups, dev_excluded, quarantine, safe


def identities(v1, core, args):
    need(args.train_capture_sha256 == TRAIN_CAPTURE, "training-capture-pin")
    dev, dev_groups = v1.frozen_dev(core, args.dev_projection)
    raw = core.open_owner_source(args.train_input, v1.TRAIN, args.train_capture_sha256)
    receipt = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "v1_stage_sha256": V1_SHA,
        "v1_stop_sha256": V1_STOP_SHA, "frozen_dev_source_safe_sha256": v1.DEV_SHA,
        "train_git_blob_sha1": v1.TRAIN["git_blob_sha1"], "train_capture_sha256": digest(raw),
        "original_dev_components": dev_groups, "frozen_dev_rewritten": False,
        "dev_gold_or_intervention_opened": False, "native_predictions_opened": False,
        "tool_sha256": digest(Path(__file__).read_bytes()),
    }
    return dev, raw, receipt


def aggregate_diagnosis(v1, core, args):
    dev, raw, receipt = identities(v1, core, args)
    *_, info = diagnosed(v1, core, dev, raw, v1.TRAIN)
    return receipt | {"status": "count_only_training_source_diagnosis", "census": info,
                      "private_wires_written": False}


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("dev-projection", "train-input", "diagnosis-output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--train-capture-sha256", required=True)
    args = cli.parse_args()
    try:
        v1, core = load_v1()
        safe = aggregate_diagnosis(v1, core, args)
        raw = core.encode(safe)
        core.write_exclusive(args.diagnosis_output, raw)
    except (OSError, ValueError, TypeError, KeyError):
        raise SystemExit("owner-local-finqa-diagnosis-stopped") from None
    print(core.encode({"diagnosis_sha256": digest(raw), "census": safe["census"]}).decode(), end="")


if __name__ == "__main__":
    main()
