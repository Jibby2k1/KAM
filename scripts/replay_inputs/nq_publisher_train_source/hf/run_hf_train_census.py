"""Run the known-scope source census in the independently pinned HF train container."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path

import fresh_nq_geometry as geometry
import history_inventory as history
import nq_parquet_source as parquet
import run_source_census as census
import source_components as graph
import train_annotation as annotation


def run(args):
    census.require(args.seal == (args.hmac_key is not None), "only a requested provisional role seal uses an owner HMAC key")
    census.require((args.extra_ledger is None) == (args.extra_ledger_sha256 is None), "additional history requires an independent SHA-256")
    census.pinned_bytes(args.protocol, args.protocol_sha256, check_only=True)
    census.owner_directory(args.out.parent)
    census.require(not os.path.lexists(args.out), "source census output already exists")
    registered, member_meta = parquet.load_registry(args.authority)
    known, _, nq_docs = history.trusted_reservations(args.nq_manifests)
    history_report = {"named_sources": {}, "unavailable": {}}
    if args.extra_ledger is not None:
        sealed = census.pinned_bytes(args.extra_ledger, args.extra_ledger_sha256, private=True)
        extra, history_report = census.parse_extra(census.decode_json(sealed))
        known += tuple(extra)
    key = census.owner_key(args.hmac_key) if args.seal else None
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = geometry.load_archived_helpers()
    with ExitStack() as stack:
        def member(name):
            return parquet.open_train_shard(stack, args.shard_root, name, member_meta[name])

        def render(row):
            return geometry.render_candidate(row, tokenizer, helpers)

        prefixes, ranked, results = parquet.run_registered_prefixes(member, args.max_prefix, known, render, registered)
    final = prefixes[-1]
    safe = {"study": "kam-nq-fresh-publisher-train-hf-parquet-source-v1", "protocol_sha256": args.protocol_sha256,
            "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "base_driver_sha256": census.module_hash(census),
            "tokenizer_sha256": census.TOKENIZER_PIN, "tokenizer_config_sha256": census.TOKENIZER_CONFIG_PIN,
            "graph_sha256": census.module_hash(graph), "history_projector_sha256": census.module_hash(history),
            "annotation_sha256": census.module_hash(annotation), "geometry_sha256": census.module_hash(geometry),
            "container_restoration_sha256": census.module_hash(parquet), "metadata_sha256": parquet.AUTHORITY_SHA256,
            "history_ledger_sha256": args.extra_ledger_sha256, "source_metadata": [member_meta[name] for name in final["shards"]],
            "hf_revision": parquet.REVISION, "hf_original_builder_sha256": parquet.BUILDER_SHA256, "registered_prefix_plan": parquet.PREFIX_PLAN,
            "source_container": "official_hf_default_train_parquet", "original_gcs_member_byte_equivalence_claimed": False,
            "historical_nq": nq_docs, "additional_known_history": history_report, "overlap_scope": "authenticated_known_roles_only",
            "scope_limits": list(census.BASELINE_LIMITS), "witness_graph_policy": census.WITNESS_POLICY, "prefixes": prefixes,
            "first_passing_prefix": final["prefix"] if ranked is not None else None,
            "status": "provisional_capacity_pass" if ranked is not None else "registered_rule_stopped" if final["prefix"] == parquet.PREFIX_PLAN[-1]
                      else "expand_only_to_next_registered_prefix",
            "model_run": False, "mechanism_or_score_used": False, "observer_review": "not_run", "worker_tokens_materialized": False}
    print(census.publish(args.out, safe, ranked, results, key), "source-capacity.safe.json")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("protocol", "authority", "shard-root", "nq-manifests", "tokenizer-root", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    for name in ("extra-ledger", "hmac-key"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--extra-ledger-sha256")
    cli.add_argument("--max-prefix", type=int, choices=parquet.PREFIX_PLAN, default=parquet.PREFIX_PLAN[0])
    cli.add_argument("--seal", action="store_true")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
