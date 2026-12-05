#!/usr/bin/env python3
"""Run the registered native cube on the separately issued Georgia role."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import propagation_wire
import residual_core
import run_cube as transport
import run_propagation as propagation
from run_partition import read_json
from transport_corners import EARLY_LAYER, LATE_LAYER, SITES, require
from up_exchange import same_words

PROTOCOL = "c64b47ee2c0bfeb1661c77c1f5b887bbb66ccbdb2e994b4475959485a306ca40"
SOURCE_STAGE = "4665ada3c6b110adbd0feaa8a72d22857cc8100d4c1e41b18d1951034fcc1191"
REGISTRATION = "04e45d0ab6fc5184e9147d31f8a8422367fc2022b22cc8cf4fea3ef31c37689b"
ISSUANCE = "d9775fbe38856be4ab4035f4f7f2878ce7645ce1ac42858b991a4d5514bb0a3f"
WIRE = "dcd512116cfc44a25b6369dbc9a0f4f348eb47d1c2aa7f0a2440e72117749dce"
TRANSPORT_STAGE = "3b72fecba349a1aa2f76cbbbd859e7b0dfeae136ec8ee648d4b132869ee44dd4"
WIRE_STUDY = "kam-georgia-pl2020-cube-blind-wire-v1"
WORKER_STUDY = "kam-census-georgia-cube-native-worker-v1"
TAPE_STUDY = "kam-census-georgia-cube-native-tape-v1"
FILES = {"PROSPECT.md", "run_georgia.py", "fixture_georgia_native.py", "georgia.sbatch"}

SHARDS, support_cases = propagation_wire.SHARDS, propagation_wire.support_cases
CubeTransport, CORNERS, REGIONS = transport.CubeTransport, transport.CORNERS, transport.REGIONS
CORE, SUPPORT, HEADS = transport.CORE, transport.SUPPORT, transport.HEADS
LANES_PER_SHARD = transport.LANES_PER_SHARD
RECEIPT_NAME, TAPE_NAME = transport.RECEIPT_NAME, transport.TAPE_NAME
FIDELITY = {key: count for key, count in transport.FIDELITY.items() if not key.startswith("prior_")}


def validate_georgia_wire(payload):
    require(type(payload) is dict and payload.get("study") == WIRE_STUDY,
            "independent Georgia wire required")
    return propagation_wire.validate_wire(payload | {"study": propagation_wire.WIRE_STUDY})


def admit_wire(native, stage, shard):
    blind = stage / "georgia-worker"
    require(native.owner_directory(blind) and native.owner_directory(stage / "results")
            and {p.name for p in blind.iterdir()} == {"issuance.safe.json", "wire.private.json"}
            and not any(os.path.lexists(stage / name) for name in ("owner", "orientation.private.json")),
            "worker requires a separate Georgia blind-only role")
    issuance = read_json(native, blind / "issuance.safe.json", ISSUANCE)
    expected = {"study": "kam-georgia-pl2020-cube-source-issuance-v1", "state_fips": "13",
                "source_stage_sha256": SOURCE_STAGE, "protocol_sha256": PROTOCOL,
                "registration_sha256": REGISTRATION, "issued_families_by_target_row": [6]*4,
                "issued_views": 864, "target_swaps": 864, "equal_target_swaps": 432,
                "geometry_pass": True, "scoring_authorized": False, "completed_model_forwards": 0,
                "prior_owner_files_opened": False, "tokenizer_sha256": native.TOKENIZER_PIN,
                "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN}
    require(all(issuance.get(key) == value for key, value in expected.items())
            and issuance["artifacts"]["wire_sha256"] == WIRE
            and issuance["native_readout_geometry"] == {"width": 105, "last_menu_token": 97,
                                                       "answer_prefix_colon": 104, "row_span_words": 9},
            "Georgia source receipt did not bind the independent fixed role")
    payload = read_json(native, blind / "wire.private.json", WIRE)
    cases = validate_georgia_wire(payload)
    return propagation_wire.shard_cases(cases, shard)


def verify_stage(args, native):
    stage = Path(__file__).resolve().parent
    require(native.owner_directory(stage) and args.stage_manifest == stage / "SOURCE.sha256",
            "registered Georgia scoring stage required")
    transport.verify_manifest(native, stage, args.stage_manifest, args.stage_sha256, FILES, PROTOCOL,
                              private=True)
    reused = Path(transport.__file__).resolve().parent
    transport.verify_manifest(native, reused, reused / "SOURCE.sha256", TRANSPORT_STAGE,
                              transport.FILES, transport.PROTOCOL, private=False)
    for dependency in (transport.PROPAGATION, transport.PARTITION):
        directory = Path(dependency.module.__file__).resolve().parent
        transport.verify_manifest(native, directory, directory / "SOURCE.sha256",
                                  dependency.stage_sha256, dependency.files,
                                  dependency.module.PROTOCOL, private=False)
    for module, pin in propagation.DEPENDENCIES:
        native.signed(Path(module.__file__), pin, return_bytes=False)
    return stage


@torch.inference_mode()
def run_case(case_pack, reader, modules, *, hidden, support):
    case = case_pack.native
    transport = CubeTransport(modules[EARLY_LAYER], modules[LATE_LAYER], case.row_spans, case_pack.late_sites, hidden)
    start = reader.calls
    counts = dict.fromkeys((*FIDELITY, *(f"zero_{name}_checks" for name in REGIONS)), 0)
    edges = tuple(sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id))
    require(len(edges) == 36 and len(case.views) == 36, "registered per-county target trajectory roster changed")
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
                edited = transport.early(reader, host, donor, slots)
                counts["early_trajectory"] += 1
                values, geometry, zero = transport.cross_cube(reader, host, edited)
                counts["full_edit_copy"] += 1
                counts["cube_reads"] += len(CORNERS) - 2
                corners = {name: residual_core.native_report(values[name], reader.native) for name in CORNERS}
                for name in REGIONS:
                    counts[f"zero_{name}_checks"] += int(zero[name])
                lanes[lane] = {"early_geometry": edited.source_geometry,
                               "cube": {"corners": corners, "late_geometry": geometry, "zero_region_exact": zero}}
            hosts[side] = lanes
        scored.append({"id": edge.id, "hosts": hosts})
    forwards = reader.calls - start
    require(forwards == 1224 + (8 if support else 0), "per-county native B1 count changed")
    return {"id": case.id, "stock": stock_reports, "edges": scored, "support": support, "forward_count": forwards}, counts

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
    output = stage / "results" / f"georgia-cube-{array}-{args.shard_index}"
    require(not os.path.lexists(output), "native output already exists")
    cases = admit_wire(native, stage, args.shard_index)
    require(all(case.width == 105 and case.late_sites["last_menu_token"] == 97
                and case.late_sites["answer_prefix_colon"] == 104
                and all(stop - start == 9 for start, stop in case.native.row_spans) for case in cases),
            "registered 98+6+1 production word geometry changed")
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
            record, counts = run_case(case, reader, modules,
                                      hidden=propagation.HIDDEN, support=case.id in supports)
            records.append(record)
            aggregate.update(counts)
    require(len(records) == propagation.FAMILIES and reader.calls == CORE + SUPPORT and reader.heads == HEADS
            and all(aggregate[key] == count for key, count in FIDELITY.items())
            and all(0 <= aggregate[f"zero_{name}_checks"] <= LANES_PER_SHARD for name in REGIONS)
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "technical fidelity, runtime or registered count missing")
    metadata = {"phase": "blind_georgia_cube", "job_id": job, "array_job_id": array, "shard_index": args.shard_index,
                "families": propagation.FAMILIES, "views": propagation.VIEWS, "target_edges": propagation.TARGET_EDGES,
                "layers": list(propagation.LAYERS), "option_token_ids": list(propagation.CHOICES), "protocol_sha256": PROTOCOL,
                "stage_sha256": args.stage_sha256, "source_issuance_sha256": ISSUANCE,
                "source_wire_sha256": WIRE, "native_helper_sha256": propagation.NATIVE_HELPER,
                "precision": native.REFERENCE_PRECISION, "model_receipt_sha256": native.MODEL_RECEIPT,
                "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                "native_forward_count": reader.calls, "head_reprojection_count": reader.heads,
                "support_widths": support_widths, "fidelity": dict(aggregate), "owner_orientation_opened": False,
                "confirmation_opened": False, "hidden_states_serialized": False,
                "source_registration_sha256": REGISTRATION, "source_stage_sha256": SOURCE_STAGE,
                "transport_stage_sha256": TRANSPORT_STAGE, "historical_score_tapes_opened": False}
    return publish(native, output, metadata, records)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("native-helper", "stage-manifest", "model-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--shard-index", type=int, choices=SHARDS, required=True)
    try:
        pin = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as problem:
        raise SystemExit(f"Georgia blind cube worker stopped ({type(problem).__name__}).") from None
    print(pin, RECEIPT_NAME)


if __name__ == "__main__":
    main()
