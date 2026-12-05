#!/usr/bin/env python3
"""Replay the frozen Texas prompt/assistant partition with the answer colon at stock."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import torch

import residual_core
import run_propagation as previous
from propagation_wire import SHARDS, support_cases
from transport_corners import EARLY_LAYER, LATE_LAYER, SITES, Transport, require, same_words
from span_exchange import dose_geometry
from up_exchange import copy_layout, exact_layout


PROTOCOL = "65d75168000f241d4522f765315776dae3b14e72fe4f6caeb93477df7f759ca1"
PRIOR_GRADE = "eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5"
PRIOR_STAGE = "45646fe62638078444d519113c95a4b24a8dc6be7afc5a8f024e8aac285f0b0d"
PRIOR_PINS = (
    ("54272288", "276bddeb95242caac265a33762d200a688cb9380122aa8b0cce612eb31314044",
     "b581374a691d5c3766beac3581ca5bda368e8c3985b3d097f27acce03d71e0bd"),
    ("54272289", "6758e3d3457a126e313c8886ffa3100bd4ebf94225487c5d2cdfef463bd75624",
     "c9426625cef900dac57e18c3895f644bb89279a9f31b54704cdd6a45e94bcf8b"),
    ("54272270", "1a51832bd3d0d68a321f6f1a55288ecfa859db4d3f7d802cefacdfb146b2d0f2",
     "becba97fed02579ee70b210c0e6c7edc40b8f8ff8eb5a15f0d44919fd36ffeff"),
)
PRIOR_ARRAY = "54272270"
WORKER_STUDY = "kam-census-texas-partition-native-worker-v1"
TAPE_STUDY = "kam-census-texas-partition-native-tape-v1"
FILES = {"PROSPECT.md", "partition.sbatch", "run_partition.py", "fixture_partition.py"}
RECEIPT_NAME, TAPE_NAME = "partition-worker.safe.json", "partition-tape.private.json"
CORE, SUPPORT, HEADS = 5184, 16, 4
FIDELITY = {"stock_copy": 288, "early_trajectory": 1152, "partition_reads": 3456,
            "prior_stock_equal": 288, "prior_early_equal": 1152, "prior_complement_equal": 1152,
            "support_plain_stock": 4, "support_early_self": 4, "support_late_self": 8, "support_head": 4}
REGIONS = ("prompt", "bridge")


class PartitionTransport(Transport):
    def __init__(self, *args):
        super().__init__(*args)
        self.bridge_start = self.sites["last_menu_token"] + 1
        self.colon = self.sites["answer_prefix_colon"]
        require(self.colon - self.bridge_start == 6, "expected exactly six assistant bridge positions")
        self.bands = {"prompt": slice(0, self.bridge_start), "bridge": slice(self.bridge_start, self.colon)}

    @torch.inference_mode()
    def cross_partition(self, reader, host, edited):
        self._scope(host, edited, SITES[0])
        stock, early = host.late, edited.late
        scores = {"00": host.logits}
        geometry = {name: dose_geometry(stock[:, rows], early[:, rows]) for name, rows in self.bands.items()}
        for corner in ("10", "01", "11"):
            issued = copy_layout(stock)
            for name, from_edit in zip(REGIONS, corner, strict=True):
                source = early if from_edit == "1" else stock
                rows = self.bands[name]
                issued[:, rows].copy_(source[:, rows])
                require(same_words(issued[:, rows], source[:, rows]), "partition did not copy exact native region words")
            require(exact_layout(issued) == exact_layout(stock)
                    and same_words(issued[:, self.colon:], stock[:, self.colon:]),
                    "partition changed the stock colon or physical layout")
            scores[corner] = self._late_read(reader, host, issued)
        zero = {name: metrics["changed_rows"] == 0 for name, metrics in geometry.items()}
        for name, pairs in (
            ("prompt", (("00", "10"), ("01", "11"))),
            ("bridge", (("00", "01"), ("10", "11"))),
        ):
            if zero[name]:
                require(all(same_words(scores[a], scores[b]) for a, b in pairs),
                        "word-identical region differed at the full vocabulary")
        return scores, geometry, zero


def keyed(rows):
    by_id = {row["id"]: row for row in rows}
    require(len(rows) == len(by_id), "duplicate predecessor row")
    return by_id


def same_report(new, old):
    # Exact JSON float spellings retain signed zero in promoted BF16 scalars.
    def words(record):
        return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return words(new) == words(old)


@torch.inference_mode()
def run_case(case_pack, prior_case, reader, modules, *, hidden, support):
    case = case_pack.native
    transport = PartitionTransport(modules[EARLY_LAYER], modules[LATE_LAYER], case.row_spans,
                                   case_pack.late_sites, hidden)
    start = reader.calls
    counts = dict.fromkeys((*FIDELITY, "zero_prompt_checks", "zero_bridge_checks"), 0)
    edges = tuple(sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id))
    old_stock, old_edges = keyed(prior_case["stock"]), keyed(prior_case["edges"])
    require(prior_case["id"] == case.id and set(old_stock) == set(case.views)
            and set(old_edges) == {edge.id for edge in case.edges} and len(edges) == 36,
            "predecessor roster differs from the exact repeated source")
    support_edge = edges[0]
    support_ids = {support_edge.left, support_edge.right} if support else set()
    captures, final, stock_reports = {}, {}, []
    for identity, tokens in sorted(case.views.items()):
        if identity in support_ids:
            captures[identity], final[identity] = reader.stock_and_final(transport, tokens)
        else:
            captures[identity] = transport.stock(reader, tokens)
        host = captures[identity]
        transport.stock_copy(reader, host)
        counts["stock_copy"] += 1
        score = residual_core.native_report(host.logits, reader.native)
        require(same_report(score, old_stock[identity]["score"]), "previous stock scores did not replay")
        counts["prior_stock_equal"] += 1
        stock_reports.append({"id": identity, "score": score})

    for identity in sorted(support_ids):
        host = captures[identity]
        require(same_words(reader(list(host.tokens)), host.logits), "unhooked stock support vocabulary differed")
        counts["support_plain_stock"] += 1
        transport.early_self_copy(reader, host, (case.target_row,))
        counts["support_early_self"] += 1
        for site in SITES:
            transport.late_site_self_copy(reader, host, site)
            counts["support_late_self"] += 1
        require(same_words(reader.reproject(final[identity]), host.logits), "exact head-only support reprojection differed")
        counts["support_head"] += 1

    scored = []
    for edge in edges:
        hosts = {}
        for side, identities in (("left", (edge.left, edge.right)), ("right", (edge.right, edge.left))):
            host, donor = (captures[identity] for identity in identities)
            lanes = {}
            early_lanes = previous.early_lanes(case, edge)
            for lane, source_slots in early_lanes.items():
                prior = old_edges[edge.id]["hosts"][side][lane]["sites"][SITES[0]]["corners"]
                edited = transport.early(reader, host, donor, source_slots)
                counts["early_trajectory"] += 1
                require(same_report(residual_core.native_report(edited.logits, reader.native), prior["11"]),
                        "previous fully edited scores did not replay")
                counts["prior_early_equal"] += 1
                words, geometry, zero = transport.cross_partition(reader, host, edited)
                counts["partition_reads"] += 3
                corners = {name: residual_core.native_report(value, reader.native) for name, value in words.items()}
                require(same_report(corners["00"], prior["00"]) and same_report(corners["11"], prior["01"]),
                        "repeated stock and colon-restored anchors did not replay")
                counts["prior_complement_equal"] += 1
                for name in REGIONS:
                    counts[f"zero_{name}_checks"] += int(zero[name])
                lanes[lane] = {"early_geometry": edited.source_geometry,
                               "partition": {"corners": corners, "late_geometry": geometry,
                                             "zero_region_exact": zero}}
            hosts[side] = lanes
        scored.append({"id": edge.id, "hosts": hosts})
    forwards = reader.calls - start
    require(forwards == 648 + (8 if support else 0), "per-county B1 count changed")
    return {"id": case.id, "stock": stock_reports, "edges": scored, "support": support,
            "forward_count": forwards}, counts


def read_json(native, path, pin):
    return json.loads(native.signed(path, pin, owner_private=True), object_pairs_hook=native.unique_fields)


def verify_stage(args, native):
    stage = Path(__file__).resolve().parent
    require(native.owner_directory(stage) and args.stage_manifest == stage / "SOURCE.sha256"
            and args.protocol == stage / "PROSPECT.md" and args.protocol_sha256 == PROTOCOL,
            "a new exact protected stage and prospect are required")
    manifest = native.signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    rows = tuple(line.split("  ") for line in manifest.splitlines())
    members = {name: checksum for checksum, name in rows}
    require(set(members) == FILES and len(rows) == len(members) and members["PROSPECT.md"] == PROTOCOL,
            "new partition stage roster differs")
    for name, pin in members.items():
        native.signed(stage / name, pin, owner_private=True, return_bytes=False)
    for module, pin in previous.DEPENDENCIES:
        native.signed(Path(module.__file__), pin, return_bytes=False)
    archive = args.previous_stage
    require(native.owner_directory(archive) and Path(previous.__file__).resolve().parent == archive
            and native.owner_directory(archive / "results"), "wrong predecessor code or output directory")
    manifest = native.signed(archive / "SOURCE.sha256", PRIOR_STAGE).decode("ascii", "strict")
    for line in manifest.splitlines():
        pin, name = line.split("  ")
        require(name in previous.STAGE_FILES, "unknown predecessor stage manifest member")
        native.signed(archive / name, pin, return_bytes=False)
    return stage


def predecessor(args, native):
    raw_job, receipt_pin, tape_pin = PRIOR_PINS[args.shard_index]
    root = args.previous_stage / "results" / f"propagation-{PRIOR_ARRAY}-{args.shard_index}"
    require(native.owner_directory(root), "unprotected predecessor worker results")
    grade = read_json(native, args.previous_grade, PRIOR_GRADE)
    metadata = grade["native_workers"][args.shard_index]
    require(grade["grade_job"] == "54273371" and grade["native_array_job"] == PRIOR_ARRAY
            and grade["native_stage_sha256"] == PRIOR_STAGE and grade["protocol_sha256"] == previous.PROTOCOL
            and grade["source_issuance_sha256"] == previous.ISSUANCE and grade["source_wire_sha256"] == previous.WIRE
            and grade["confirmation_opened"] is False and grade["individual_records_exported"] is False
            and grade["all_native_shards_authenticated_before_labels"] is True
            and metadata["raw_job_id"] == raw_job and metadata["shard_index"] == args.shard_index
            and metadata["worker_receipt_sha256"] == receipt_pin and metadata["worker_tape_sha256"] == tape_pin,
            "predecessor CPU grade does not bind the exact native worker")
    safe = read_json(native, root / previous.RECEIPT_NAME, receipt_pin)
    require(safe["study"] == previous.WORKER_STUDY and safe["job_id"] == raw_job
            and safe["array_job_id"] == PRIOR_ARRAY and safe["shard_index"] == args.shard_index
            and safe["score_tape_sha256"] == tape_pin and safe["stage_sha256"] == PRIOR_STAGE
            and safe["owner_orientation_opened"] is False and safe["confirmation_opened"] is False,
            "predecessor native receipt changed")
    tape = read_json(native, root / previous.TAPE_NAME, tape_pin)
    require(tape["study"] == previous.TAPE_STUDY
            and {k: v for k, v in tape.items() if k not in ("study", "records")}
            == {k: v for k, v in safe.items() if k not in ("study", "score_tape_sha256")},
            "predecessor safe receipt and native score tape differ")
    return receipt_pin, tape_pin, keyed(tape["records"])


def publish(native, output, metadata, records):
    require(not os.path.lexists(output), "partition output already exists")
    pending = Path(mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    tape = native.write_once(pending / TAPE_NAME, metadata | {"study": TAPE_STUDY, "records": records})
    receipt = native.write_once(pending / RECEIPT_NAME,
                                metadata | {"study": WORKER_STUDY, "score_tape_sha256": tape})
    require(not os.path.lexists(output), "partition output appeared during sealing")
    os.rename(pending, output)
    return receipt


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = previous.load_native(args.native_helper)
    stage = verify_stage(args, native)
    job, array = native.scheduler_identity(args.shard_index, os.environ)
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000"
            and os.environ.get("SLURM_JOB_ACCOUNT") in ("joel.harley", "uf-dsi"),
            "registered non-Bala HPG allocation required")
    result = stage / "results" / f"partition-{array}-{args.shard_index}"
    require(not os.path.lexists(result), "native output already exists")
    cases = previous.admit_wire(args, native, stage)
    receipt_pin, tape_pin, old = predecessor(args, native)
    require(set(old) == {case.id for case in cases}, "predecessor county roster differs")
    supports, support_widths = support_cases(cases)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "registered RTX BF16 reader runtime required")
    model = native.load_reader(native.admit_model(args.model_root))
    modules = {layer: model.model.layers[layer-1] for layer in previous.LAYERS}
    reader = previous.NativeReader(model, native, device="cuda", mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                                   max_calls=CORE+SUPPORT, max_heads=HEADS)
    records, aggregate = [], Counter()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for case in cases:
            record, counts = run_case(case, old[case.id], reader, modules, hidden=previous.HIDDEN, support=case.id in supports)
            records.append(record)
            aggregate.update(counts)
    require(len(records) == previous.FAMILIES and reader.calls == CORE+SUPPORT and reader.heads == HEADS
            and all(aggregate[key] == count for key, count in FIDELITY.items())
            and all(0 <= aggregate[f"zero_{name}_checks"] <= 1152 for name in REGIONS)
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "technical fidelity, runtime or registered count missing")
    metadata = {"phase": "blind_partition", "job_id": job, "array_job_id": array, "shard_index": args.shard_index,
                "families": previous.FAMILIES, "views": previous.VIEWS, "target_edges": previous.TARGET_EDGES,
                "layers": list(previous.LAYERS), "option_token_ids": list(previous.CHOICES), "protocol_sha256": PROTOCOL,
                "stage_sha256": args.stage_sha256, "source_issuance_sha256": previous.ISSUANCE,
                "source_wire_sha256": previous.WIRE, "native_helper_sha256": previous.NATIVE_HELPER,
                "precision": native.REFERENCE_PRECISION, "model_receipt_sha256": native.MODEL_RECEIPT,
                "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                "native_forward_count": reader.calls, "head_reprojection_count": reader.heads,
                "support_widths": support_widths, "fidelity": dict(aggregate), "owner_orientation_opened": False,
                "confirmation_opened": False, "hidden_states_serialized": False, "prior_native_array_job": PRIOR_ARRAY,
                "prior_worker_receipt_sha256": receipt_pin, "prior_score_tape_sha256": tape_pin,
                "prior_grade_sha256": PRIOR_GRADE}
    return publish(native, result, metadata, records)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "native-helper", "protocol", "stage-manifest", "model-root",
                 "previous-stage", "previous-grade"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard-index", type=int, required=True, choices=SHARDS)
    try:
        pin = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as problem:
        raise SystemExit(f"Texas blind partition worker stopped ({type(problem).__name__}).") from None
    print(pin, RECEIPT_NAME)


if __name__ == "__main__":
    main()
