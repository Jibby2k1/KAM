#!/usr/bin/env python3
"""Replay the two new Texas region combinations and their six registered anchors."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import torch

from propagation_wire import SHARDS, support_cases
import residual_core
import run_partition as partition
import run_propagation as propagation
from run_partition import keyed, read_json, same_report
from span_exchange import dose_geometry
from transport_corners import EARLY_LAYER, LATE_LAYER, SITES, require
from up_exchange import copy_layout, exact_layout, same_words


PROTOCOL = "84cb06a86b8ba2afd07b76dee548a85d0478dd5484ebbf00d80bd4901235bd2e"
WORKER_STUDY = "kam-census-texas-cube-native-worker-v1"
TAPE_STUDY = "kam-census-texas-cube-native-tape-v1"
FILES = {"PROSPECT.md", "cube.sbatch", "run_cube.py", "fixture_cube.py"}
RECEIPT_NAME, TAPE_NAME = "cube-worker.safe.json", "cube-tape.private.json"
CORE, SUPPORT, HEADS = 9792, 16, 4
LANES_PER_SHARD = 1152
REGIONS = ("colon", "prompt", "bridge")
CORNERS = tuple("".join(bits) for bits in product("01", repeat=3))
PROPAGATION_CORNERS = {"000": "00", "011": "01", "100": "10", "111": "11"}
PARTITION_CORNERS = {"000": "00", "001": "01", "010": "10", "011": "11"}
FIDELITY = {
    "stock_copy": 288, "early_trajectory": LANES_PER_SHARD,
    "full_edit_copy": LANES_PER_SHARD, "cube_reads": 6 * LANES_PER_SHARD,
    "prior_propagation_stock_equal": 288, "prior_partition_stock_equal": 288,
    "prior_propagation_equal": 4 * LANES_PER_SHARD, "prior_partition_equal": 4 * LANES_PER_SHARD,
    "support_plain_stock": 4, "support_early_self": 4, "support_late_self": 8, "support_head": 4,
}


@dataclass(frozen=True)
class Prior:
    module: ModuleType
    name: str
    stage_sha256: str
    grade_sha256: str
    grade_job: str
    array: str
    shards: tuple
    files: set

    def lineage(self, shard):
        _, receipt_pin, tape_pin = self.shards[shard]
        prefix = f"prior_{self.name}"
        return {f"{prefix}_native_array_job": self.array, f"{prefix}_worker_receipt_sha256": receipt_pin,
                f"{prefix}_score_tape_sha256": tape_pin, f"{prefix}_grade_sha256": self.grade_sha256}


PROPAGATION = Prior(propagation, "propagation", partition.PRIOR_STAGE, partition.PRIOR_GRADE,
                    "54273371", partition.PRIOR_ARRAY, partition.PRIOR_PINS, propagation.STAGE_FILES)
PARTITION = Prior(
    partition, "partition", "968126aba767baed709796f9d35b0ae61f0cca01c636e184720404badc1fb880",
    "950d4b4e97b5a603d60b39d132e01d8a5f5381dd830a1303390a430b972f3110", "54278346", "54278042",
    (
        ("54278148", "efef622c393d873d0a5c93c1cd9244a2604dec3c5c84c4e18541a44207bdd6b8",
         "8f139924590988b0db41e3c693f042484bb9fc13a8459241cc37e0aafbd3bf93"),
        ("54278149", "c252a3a6627d0f4d58ff5a599d42f27d9842f278bd36ee5e96da4db081e8aac6",
         "0f6390bc04eddde464a30ae442cabfe673210e4413f4f3731ce539a5d906ac1a"),
        ("54278042", "a6fb84ebff618dd374d1154a3da253ff2518cf127404e5b3fc2eabc5dd77eb52",
         "711857127aff763daa38ff6e1927ddefd7431c4713974bada5a4f797988039e3"),
    ),
    partition.FILES,
)


class CubeTransport(partition.PartitionTransport):
    def __init__(self, *args):
        super().__init__(*args)
        self.regions = {"colon": slice(self.colon, self.colon + 1), **self.bands}
        covered = sorted(position for region in self.regions.values() for position in range(region.start, region.stop))
        require(covered == list(range(self.width)), "registered three regions do not partition the physical sequence")

    @torch.inference_mode()
    def cross_cube(self, reader, host, edited):
        self._scope(host, edited, SITES[0])
        stock, early = host.late, edited.late
        # Current native capture plus independent whole-state full-vocabulary replay already establish 000.
        # The full edited capture and this separate whole-state replay establish 111.
        self.early_copy(reader, host, edited)
        scores = {"000": host.logits, "111": edited.logits}
        geometry = {name: dose_geometry(stock[:, rows], early[:, rows]) for name, rows in self.regions.items()}
        for corner in CORNERS[1:-1]:
            issued = copy_layout(stock)
            for name, bit in zip(REGIONS, corner, strict=True):
                rows = self.regions[name]
                source = early if bit == "1" else stock
                issued[:, rows].copy_(source[:, rows])
            require(exact_layout(issued) == exact_layout(stock)
                    and all(same_words(issued[:, self.regions[name]],
                                       (early if bit == "1" else stock)[:, self.regions[name]])
                            for name, bit in zip(REGIONS, corner, strict=True)),
                    "cube did not copy every region's exact registered native words")
            scores[corner] = self._late_read(reader, host, issued)
        zero = {name: geometry[name]["changed_rows"] == 0 for name in REGIONS}
        for bit_index, name in enumerate(REGIONS):
            if zero[name]:
                pairs = ((corner, corner[:bit_index] + "1" + corner[bit_index + 1:])
                         for corner in CORNERS if corner[bit_index] == "0")
                require(all(same_words(scores[a], scores[b]) for a, b in pairs),
                        "word-identical cube region differed at the full native vocabulary")
        return scores, geometry, zero


def predecessor_case(case, old, expected_edges):
    stock, edges = keyed(old["stock"]), keyed(old["edges"])
    require(old["id"] == case.id and tuple(stock) == tuple(sorted(case.views))
            and tuple(edges) == tuple(sorted(expected_edges)),
            "predecessor roster or view and edge ordering changed")
    return stock, edges


def compare_corners(cube, old, mapping, description):
    require(set(old) == set(mapping.values()) and all(same_report(cube[new], old[prior]) for new, prior in mapping.items()),
            f"previous {description} native corners did not exactly replay")
    return len(mapping)


@torch.inference_mode()
def run_case(case_pack, prior_propagation, prior_partition, reader, modules, *, hidden, support):
    case = case_pack.native
    transport = CubeTransport(modules[EARLY_LAYER], modules[LATE_LAYER], case.row_spans, case_pack.late_sites, hidden)
    start = reader.calls
    counts = dict.fromkeys((*FIDELITY, *(f"zero_{name}_checks" for name in REGIONS)), 0)
    edges = tuple(sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id))
    require(len(edges) == 36 and len(case.views) == 36, "registered per-county target trajectory roster changed")
    propagation_stock, propagation_edges = predecessor_case(case, prior_propagation, [edge.id for edge in case.edges])
    partition_stock, partition_edges = predecessor_case(case, prior_partition, [edge.id for edge in edges])
    support_ids = {edges[0].left, edges[0].right} if support else set()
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
        for name, old in (("propagation", propagation_stock), ("partition", partition_stock)):
            require(same_report(score, old[identity]["score"]), f"previous {name} stock scores did not exactly replay")
            counts[f"prior_{name}_stock_equal"] += 1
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
            for lane, slots in propagation.early_lanes(case, edge).items():
                old_propagation = propagation_edges[edge.id]["hosts"][side][lane]["sites"][SITES[0]]["corners"]
                old_partition = partition_edges[edge.id]["hosts"][side][lane]["partition"]["corners"]
                edited = transport.early(reader, host, donor, slots)
                counts["early_trajectory"] += 1
                values, geometry, zero = transport.cross_cube(reader, host, edited)
                counts["full_edit_copy"] += 1
                counts["cube_reads"] += len(CORNERS) - 2
                corners = {name: residual_core.native_report(values[name], reader.native) for name in CORNERS}
                counts["prior_propagation_equal"] += compare_corners(corners, old_propagation,
                                                                    PROPAGATION_CORNERS, "propagation")
                counts["prior_partition_equal"] += compare_corners(corners, old_partition,
                                                                  PARTITION_CORNERS, "partition")
                for name in REGIONS:
                    counts[f"zero_{name}_checks"] += int(zero[name])
                lanes[lane] = {"early_geometry": edited.source_geometry,
                               "cube": {"corners": corners, "late_geometry": geometry, "zero_region_exact": zero}}
            hosts[side] = lanes
        scored.append({"id": edge.id, "hosts": hosts})
    forwards = reader.calls - start
    require(forwards == 1224 + (8 if support else 0), "per-county native B1 count changed")
    return {"id": case.id, "stock": stock_reports, "edges": scored, "support": support, "forward_count": forwards}, counts


def verify_manifest(native, root, path, pin, files, protocol_pin, *, private):
    manifest = native.signed(path, pin, owner_private=private).decode("ascii", "strict")
    rows = [line.split("  ") for line in manifest.splitlines()]
    members = {name: digest for digest, name in rows}
    require(set(members) == files and len(members) == len(rows) and members["PROSPECT.md"] == protocol_pin,
            "registered manifest file roster changed")
    for name, digest in members.items():
        member = root / name
        require(not member.is_symlink(), "manifest member is a symbolic link")
        native.signed(member, digest, owner_private=private, return_bytes=False)


def verify_stage(args, native):
    stage = Path(__file__).resolve().parent
    require(native.owner_directory(stage) and args.stage_manifest == stage / "SOURCE.sha256"
            and args.protocol == stage / "PROSPECT.md" and args.protocol_sha256 == PROTOCOL,
            "a new exact owner-only cube stage and prospect are required")
    verify_manifest(native, stage, args.stage_manifest, args.stage_sha256, FILES, PROTOCOL, private=True)
    for prior in (PROPAGATION, PARTITION):
        archive = getattr(args, f"{prior.name}_stage")
        require(archive != stage and native.owner_directory(archive) and native.owner_directory(archive / "results")
                and Path(prior.module.__file__).resolve().parent == archive
                and getattr(args, f"{prior.name}_grade") == stage / f"prior-{prior.name}-grade.safe.json",
                "wrong predecessor code, protected result directory or digest-only grade copy")
        verify_manifest(native, archive, archive / "SOURCE.sha256", prior.stage_sha256,
                        prior.files, prior.module.PROTOCOL, private=False)
    for module, pin in propagation.DEPENDENCIES:
        native.signed(Path(module.__file__), pin, return_bytes=False)
    return stage


def predecessor(native, prior, archive, safe_grade, shard):
    raw_job, receipt_pin, tape_pin = prior.shards[shard]
    grade = read_json(native, safe_grade, prior.grade_sha256)
    require(grade["grade_job"] == prior.grade_job and grade["native_array_job"] == prior.array
            and grade["native_stage_sha256"] == prior.stage_sha256 and grade["protocol_sha256"] == prior.module.PROTOCOL
            and grade["source_issuance_sha256"] == propagation.ISSUANCE and grade["source_wire_sha256"] == propagation.WIRE
            and grade["model_receipt_sha256"] == native.MODEL_RECEIPT and grade["precision"] == native.REFERENCE_PRECISION
            and grade["tokenizer_sha256"] == native.TOKENIZER_PIN and grade["tokenizer_config_sha256"] == native.TOKENIZER_CONFIG_PIN
            and grade["confirmation_opened"] is False and grade["individual_records_exported"] is False
            and len(grade["native_workers"]) == len(SHARDS), "wrong predecessor aggregate or source lineage")
    authentication_key = ("all_native_shards_authenticated_before_labels" if prior.name == "propagation"
                          else "all_current_and_prior_shards_authenticated_before_labels")
    metadata = grade["native_workers"][shard]
    require(grade[authentication_key] is True and metadata["raw_job_id"] == raw_job and metadata["shard_index"] == shard
            and metadata["worker_receipt_sha256"] == receipt_pin and metadata["worker_tape_sha256"] == tape_pin,
            "predecessor grade did not bind this exact native worker and tape")
    root = archive / "results" / f"{prior.name}-{prior.array}-{shard}"
    require(native.owner_directory(root), "unprotected predecessor result directory")
    safe = read_json(native, root / prior.module.RECEIPT_NAME, receipt_pin)
    require(safe["study"] == prior.module.WORKER_STUDY and safe["job_id"] == raw_job and safe["array_job_id"] == prior.array
            and safe["shard_index"] == shard and safe["score_tape_sha256"] == tape_pin and safe["stage_sha256"] == prior.stage_sha256
            and safe["protocol_sha256"] == prior.module.PROTOCOL and safe["source_wire_sha256"] == propagation.WIRE
            and safe["source_issuance_sha256"] == propagation.ISSUANCE and safe["model_receipt_sha256"] == native.MODEL_RECEIPT
            and safe["precision"] == native.REFERENCE_PRECISION and safe["owner_orientation_opened"] is False
            and safe["confirmation_opened"] is False and safe["hidden_states_serialized"] is False,
            "wrong predecessor safe receipt or owner scope")
    if prior.name == "partition":
        _, propagation_receipt, propagation_tape = PROPAGATION.shards[shard]
        require(grade["prior_grade_sha256"] == safe["prior_grade_sha256"] == PROPAGATION.grade_sha256
                and grade["prior_native_array_job"] == safe["prior_native_array_job"] == PROPAGATION.array
                and metadata["prior_worker_receipt_sha256"] == safe["prior_worker_receipt_sha256"] == propagation_receipt
                and metadata["prior_score_tape_sha256"] == safe["prior_score_tape_sha256"] == propagation_tape,
                "partition lineage does not independently bind the registered propagation predecessor")
    tape = read_json(native, root / prior.module.TAPE_NAME, tape_pin)
    require(tape["study"] == prior.module.TAPE_STUDY
            and same_report({k: v for k, v in tape.items() if k not in ("study", "records")},
                            {k: v for k, v in safe.items() if k not in ("study", "score_tape_sha256")}),
            "predecessor safe receipt and authenticated score tape differ")
    return keyed(tape["records"])


def publish(native, output, metadata, records):
    require(not os.path.lexists(output), "cube output already exists")
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as scratch:
        pending = Path(scratch) / "complete"
        pending.mkdir(mode=0o700)
        tape = native.write_once(pending / TAPE_NAME, metadata | {"study": TAPE_STUDY, "records": records})
        receipt = native.write_once(pending / RECEIPT_NAME, metadata | {"study": WORKER_STUDY, "score_tape_sha256": tape})
        require(not os.path.lexists(output), "cube output appeared during sealing")
        os.rename(pending, output)
    return receipt


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = propagation.load_native(args.native_helper)
    stage = verify_stage(args, native)
    job, array = native.scheduler_identity(args.shard_index, os.environ)
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000"
            and os.environ.get("SLURM_JOB_ACCOUNT") in ("joel.harley", "uf-dsi"),
            "registered non-Bala HPG allocation required")
    output = stage / "results" / f"cube-{array}-{args.shard_index}"
    require(not os.path.lexists(output), "native output already exists")
    cases = propagation.admit_wire(args, native, stage)
    require(all(case.width == 105 and case.late_sites["last_menu_token"] == 97
                and case.late_sites["answer_prefix_colon"] == 104 for case in cases),
            "registered 98+6+1 production word geometry changed")
    priors = [predecessor(native, prior, getattr(args, f"{prior.name}_stage"),
                          getattr(args, f"{prior.name}_grade"), args.shard_index) for prior in (PROPAGATION, PARTITION)]
    require(all(tuple(old) == tuple(case.id for case in cases) for old in priors), "predecessor county roster differs")
    supports, support_widths = support_cases(cases)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "registered RTX BF16 reader runtime required")
    model = native.load_reader(native.admit_model(args.model_root))
    modules = {layer: model.model.layers[layer - 1] for layer in propagation.LAYERS}
    reader = propagation.NativeReader(model, native, device="cuda", max_calls=CORE + SUPPORT, max_heads=HEADS,
                                      mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    records, aggregate = [], Counter()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for case in cases:
            record, counts = run_case(case, *(old[case.id] for old in priors), reader, modules,
                                      hidden=propagation.HIDDEN, support=case.id in supports)
            records.append(record)
            aggregate.update(counts)
    require(len(records) == propagation.FAMILIES and reader.calls == CORE + SUPPORT and reader.heads == HEADS
            and all(aggregate[key] == count for key, count in FIDELITY.items())
            and all(0 <= aggregate[f"zero_{name}_checks"] <= LANES_PER_SHARD for name in REGIONS)
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "technical fidelity, runtime or registered count missing")
    metadata = {"phase": "blind_cube", "job_id": job, "array_job_id": array, "shard_index": args.shard_index,
                "families": propagation.FAMILIES, "views": propagation.VIEWS, "target_edges": propagation.TARGET_EDGES,
                "layers": list(propagation.LAYERS), "option_token_ids": list(propagation.CHOICES), "protocol_sha256": PROTOCOL,
                "stage_sha256": args.stage_sha256, "source_issuance_sha256": propagation.ISSUANCE,
                "source_wire_sha256": propagation.WIRE, "native_helper_sha256": propagation.NATIVE_HELPER,
                "precision": native.REFERENCE_PRECISION, "model_receipt_sha256": native.MODEL_RECEIPT,
                "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                "native_forward_count": reader.calls, "head_reprojection_count": reader.heads,
                "support_widths": support_widths, "fidelity": dict(aggregate), "owner_orientation_opened": False,
                "confirmation_opened": False, "hidden_states_serialized": False,
                **PROPAGATION.lineage(args.shard_index), **PARTITION.lineage(args.shard_index)}
    return publish(native, output, metadata, records)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "native-helper", "protocol", "stage-manifest", "model-root",
                 "propagation-stage", "propagation-grade", "partition-stage", "partition-grade"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard-index", type=int, choices=SHARDS, required=True)
    try:
        pin = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as problem:
        raise SystemExit(f"Texas blind cube worker stopped ({type(problem).__name__}).") from None
    print(pin, RECEIPT_NAME)


if __name__ == "__main__":
    main()
