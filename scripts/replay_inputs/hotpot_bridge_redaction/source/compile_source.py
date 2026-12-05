"""Owner-only publisher source intake for the separate natural-mix experiment."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import os

import cohort
import issue
import native_contract as locks

ROLE_MANIFEST = "kam-hotpot-bridge-redaction-history-authority-v1"
ROLE_KEYS = "kam-hotpot-bridge-redaction-history-keys-v1"
REQUIRED_ROLES = {
    "first_live_panel_and_native_replays", "long_hotpot_8k_and_intervention",
    "later_hotpot_supervision", "later_binding_and_native_latent", "earliest_support_link",
    "native_sentence_refit_v1", "native_routing_gate_v1", "sequential_fallback_v1",
    "conditioned_union_v1", "multi_anchor_expansion_v1", "broad_anchor_v1", "dense_hybrid_anchor_v1",
    "expansion_guard_v1", "subsequent_native_hotpot_roles",
}
DEPENDENCIES = {
    "native_source_census.py": "ee7f41c345d76fcfe8828ebc2c33244b36e81b834bfbd0c28071e14d91f1102d",
    "panel_exposure.py": "a715aefed504adbd4f688b880b29dddcceecec93249c32695d73b50142d266ef",
    "fit_probe_layout.py": "2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131",
    "tag_hotpot_evidence.py": "a1fc4d80a81b1585675bc6665aa6b1fa033433b660c68fd5fde89c6c83d506ca",
}


def history_keys(manifest_path, manifest_pin):
    locks.owner_dir(manifest_path.parent)
    data = locks.read_json(manifest_path, manifest_pin, private=True)
    locks.require(type(data) is dict and set(data) == {"study", "source_role", "roles"}
                  and data["study"] == ROLE_MANIFEST and data["source_role"] == cohort.ROLE
                  and type(data["roles"]) is dict and REQUIRED_ROLES <= set(data["roles"]),
                  "historical role manifest omits a required role")
    all_keys, unresolved, counts = set(), [], {}
    for role, record in sorted(data["roles"].items()):
        locks.require(type(record) is dict and set(record) == {"status", "file", "sha256"}
                      and record["status"] in ("complete", "unresolved"), "unsupported project role authority")
        name, pin = record["file"], record["sha256"]
        if record["status"] == "unresolved":
            unresolved.append(role)
        if name is None:
            locks.require(pin is None and record["status"] == "unresolved",
                          "complete role needs an independent signed input")
            continue
        locks.require(type(name) is str and Path(name).name == name and name != manifest_path.name,
                      "history projection must be a separate owner-side file")
        body = locks.read_json(manifest_path.parent/name, pin, private=True)
        locks.require(type(body) is dict and set(body) == {"study", "role", "source_authority_sha256", "keys"}
                      and body["study"] == ROLE_KEYS and body["role"] == role
                      and type(body["source_authority_sha256"]) is list and bool(body["source_authority_sha256"])
                      and all(type(value) is str and locks.HEX.fullmatch(value) for value in body["source_authority_sha256"])
                      and type(body["keys"]) is list and bool(body["keys"])
                      and all(type(key) is str and locks.HEX.fullmatch(key) for key in body["keys"])
                      and body["keys"] == sorted(set(body["keys"])), "private source role key projection failed admission")
        counts[role] = len(body["keys"])
        all_keys.update(body["keys"])
    return all_keys, {"unresolved_roles": unresolved, "key_count_by_role": counts, "distinct_keys": len(all_keys)}


def publisher_candidates(args, census):
    locks.require(__debug__ and census.pa.__version__ == "25.0.0" and os.environ.get("PYTHONHASHSEED") == "0",
                  "registered publisher reader and deterministic rank runtime required")
    portable, receipt, _ = census.exact_inputs(args)
    seen, candidates, counts = set(), [], Counter(dict.fromkeys(census.STAGES, 0))
    with ExitStack() as stack:
        for name, path in (("train-0", args.train_0), ("train-1", args.train_1)):
            source = stack.enter_context(census.open_source(path, name))
            chosen, ids = census.reproduce_metadata(source, name, portable, receipt["by_publisher_shard"][name])
            locks.require(seen.isdisjoint(ids), "publisher question IDs cross train shard boundaries")
            seen.update(ids)
            stream = census.admitted_rows(source, chosen, portable)
            for row in stream:
                match = census.archived_candidate(row, counts)
                if match is not None:
                    candidates.append(cohort.Candidate.from_publisher(row, match))
    locks.require(len(seen) == 90447 and counts[census.STAGES[0]] == 3794
                  and counts[census.STAGES[-1]] == len(candidates) == 1227, "exact pre-existing census changed")
    return candidates, dict(counts)


def main(args):
    import fit_probe_layout
    import native_source_census as census
    import panel_exposure
    import tag_hotpot_evidence as tags

    for module in (fit_probe_layout, census, panel_exposure, tags):
        path = Path(module.__file__)
        locks.signed(path, DEPENDENCIES[path.name], bytes_out=False)
    locks.owner_dir(args.out)
    for path in (args.base_portable, args.additions, args.key):
        locks.owner_dir(path.parent)
    locks.signed(args.base_portable, census.expanded.BASE_PORTABLE_PIN, private=True, bytes_out=False)
    locks.signed(args.additions, census.ADDITIONS_SHA256, private=True, bytes_out=False)
    locks.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    locks.signed(args.source_plan, args.source_plan_sha256, bytes_out=False)
    secret = locks.signed(args.key, args.key_sha256, private=True)
    hashes, history = history_keys(args.history, args.history_sha256)
    candidates, archive_counts = publisher_candidates(args, census)

    from transformers import AutoTokenizer

    model = args.model_root/"model"
    locks.signed(model/"tokenizer.json", locks.TOKENIZER_SHA256, bytes_out=False)
    locks.signed(model/"tokenizer_config.json", locks.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def exposure(rows, rendered):
        hits, result = issue.training_exposure(rows, rendered, tokenizer, fit_probe_layout, args.model_root, args.fit_work,
                                              args.fit_authority)
        # These fields must enter the preflight hash before the blind and owner tapes are formed.
        result.update({"historical_roles": history, "publisher_audit": archive_counts})
        return hits, result

    source, sealed = issue.assemble(candidates, hashes, tokenizer, census.archive.literal, exposure,
                                    authority=args.history_sha256, protocol=args.protocol_sha256,
                                    source_plan=args.source_plan_sha256, secret=secret,
                                    history_ready=not history["unresolved_roles"])
    return issue.publish(args, source, sealed)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "release"))
    for name in ("baseline", "base-portable", "additions", "train-0", "train-1", "history", "protocol",
                 "source-plan", "key", "model-root", "fit-work", "fit-authority", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("history-sha256", "protocol-sha256", "source-plan-sha256", "key-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--title-projection", nargs=2, required=True, metavar=("FILE", "SHA256"))
    try:
        print(main(parser.parse_args()), flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"HotpotQA source intake stopped ({type(error).__name__}).") from None
