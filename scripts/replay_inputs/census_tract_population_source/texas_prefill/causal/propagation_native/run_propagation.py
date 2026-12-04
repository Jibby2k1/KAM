#!/usr/bin/env python3
"""Score one exact blinded propagation shard with untouched native Llama B1."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from types import ModuleType

import torch

import matched_source_dose
import residual_core
import span_exchange
import up_exchange
import wire_contract
from propagation_wire import SHARDS, shard_cases, support_cases, validate_wire
from transport_corners import EARLY_LAYER, LATE_LAYER, SITES, Transport, require, same_words


PROTOCOL = "023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b"
SOURCE_PROSPECT = "70053b728b9b4b279a5a0f3973df623bef3a5b30675ec70794b4c5509e4d7b1d"
SOURCE_STAGE = "a86c0e51ce675a998684a32df0e6ae5f1d6b0a4c0fdbc77f2af2bd222c1b248a"
ISSUANCE = "887d6a9acaeae1a6791d8b98c3daea79545d2ad19fdacf162c44deac05e8bb99"
WIRE = "59bdaa07e3dd30cf78b2830b47da1fc4be1da98e3a5b65da337a6d90ade2d222"
ORIENTATION = "7058ca9fd3cda75f0f3c5d2e5a102c4c6cc6edbdd2af1b7273d34a141e68915f"
NATIVE_HELPER = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
TAPE_STUDY = "kam-census-texas-propagation-native-tape-v1"
WORKER_STUDY = "kam-census-texas-propagation-native-worker-v1"
TAPE_NAME, RECEIPT_NAME = "propagation-tape.private.json", "propagation-worker.safe.json"
CHOICES = (362, 426, 356)
FAMILIES, VIEWS, TARGET_EDGES, EQUAL_EDGES = 8, 288, 288, 144
CORE, SUPPORT, HEAD_SUPPORT = 9_216, 16, 4
HIDDEN = 4096
LAYERS = (EARLY_LAYER, LATE_LAYER)
STAGE_FILES = {"PROSPECT.md", "propagation_wire.py", "run_propagation.py", "transport_corners.py",
               "fixture_transport_corners.py", "fixture_propagation_worker.py", "propagation.sbatch"}
DEPENDENCIES = (
    (wire_contract, "49fdcba8079106b97a95c2dfeb174dbb13d5fc2e12cf94d105660652d2a83926"),
    (residual_core, "7b8a873761ba7015fd8477c20f4f3bed829cb1bca7e1a689a37f473670190825"),
    (matched_source_dose, "243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5"),
    (span_exchange, "9b9ba2b42524246fb2df1b51de3d894163c01800ac6b272709622f8b53d5991a"),
    (up_exchange, "7d982681f013fe6656c06064240b5ea441c8bd38acb48784e5eb9f0ac1975a9c"),
)
FIXED_FIDELITY = {"full_stock_copy": 288, "full_early_copy": 1440, "crossed_reads": 5760,
                  "support_plain_stock": 4, "support_early_self": 4, "support_late_self": 8, "support_head": 4}


class NativeReader:
    def __init__(self, model, native, *, device, mixed_precision, max_calls=CORE+SUPPORT, max_heads=HEAD_SUPPORT):
        self.model, self.native = model, native
        self.device, self.mixed_precision = device, mixed_precision
        self.max_calls, self.max_heads = max_calls, max_heads
        self.calls, self.heads = 0, 0

    def __call__(self, words):
        require(self.calls < self.max_calls, "registered native B1 forward cap exceeded")
        self.calls += 1
        return self.native.checked_logits(self.native.b1_last_logits(
            self.model, words, device=self.device, mixed_precision=self.mixed_precision))

    def stock_and_final(self, transport, words):
        captured = []

        def record(_module, inputs):
            require(len(inputs) == 1 and inputs[0].shape[0] == 1 and inputs[0].ndim == 2
                    and inputs[0].dtype == torch.bfloat16 and not captured, "the last physical word projection changed")
            captured.append(inputs[0].clone())

        handle = self.model.lm_head.register_forward_pre_hook(record)
        try:
            stock = transport.stock(self, words)
        finally:
            handle.remove()
        require(len(captured) == 1, "missing native head input")
        return stock, captured[0]

    def reproject(self, row):
        require(self.heads < self.max_heads, "registered head-only support cap exceeded")
        self.heads += 1
        with torch.inference_mode(), self.mixed_precision():
            words = self.model.lm_head(row)
        require(words.shape == (1, self.native.VOCABULARY) and words.dtype == torch.bfloat16,
                "native one-word LM projection changed output precision or shape")
        return self.native.checked_logits(words[0].float())


def early_lanes(case, edge):
    if edge.kind == "equal_target_swap":
        return {"equal_target_pair": edge.changed}
    other, = (i for i in edge.changed if i != case.target_row)
    return {"target": (case.target_row,), "changed_nontarget": (other,)}


@torch.inference_mode()
def run_case(propagation_case, reader, modules, *, hidden=HIDDEN, support=False):
    case = propagation_case.native
    transfer = Transport(modules[EARLY_LAYER], modules[LATE_LAYER], case.row_spans,
                         propagation_case.late_sites, hidden)
    begin = reader.calls
    banks, stock, final = {}, [], {}
    counts = dict.fromkeys((*FIXED_FIDELITY, "zero_site_checks"), 0)
    support_edge = min((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id)
    support_ids = {support_edge.left, support_edge.right} if support else set()
    for identity, tokens in sorted(case.views.items()):
        if identity in support_ids:
            banks[identity], final[identity] = reader.stock_and_final(transfer, tokens)
        else:
            banks[identity] = transfer.stock(reader, tokens)
        host = banks[identity]
        transfer.stock_copy(reader, host)
        counts["full_stock_copy"] += 1
        stock.append({"id": identity, "score": residual_core.native_report(host.logits, reader.native)})
    for identity in sorted(support_ids):
        host = banks[identity]
        require(same_words(reader(list(host.tokens)), host.logits), "unhooked plain stock support vocabulary differed")
        counts["support_plain_stock"] += 1
        transfer.early_self_copy(reader, host, (case.target_row,))
        counts["support_early_self"] += 1
        for site in SITES:
            transfer.late_site_self_copy(reader, host, site)
            counts["support_late_self"] += 1
        require(same_words(reader.reproject(final[identity]), host.logits), "exact final head support reprojection differed")
        counts["support_head"] += 1

    edges = []
    for edge in sorted(case.edges, key=lambda value: value.id):
        hosts = {}
        for name, pair in (("left", (edge.left, edge.right)), ("right", (edge.right, edge.left))):
            host, donor = (banks[identity] for identity in pair)
            lanes = {}
            for lane, slots in early_lanes(case, edge).items():
                edited = transfer.early(reader, host, donor, slots)
                transfer.early_copy(reader, host, edited)
                counts["full_early_copy"] += 1
                sites = {}
                for site in SITES:
                    corner = transfer.cross(reader, host, edited, site)
                    counts["crossed_reads"] += 2
                    require(corner.native_copies_exact, "late crossed words were not exact")
                    zero = corner.late_geometry["singleton"]["changed_rows"] == 0
                    counts["zero_site_checks"] += int(zero)
                    sites[site] = {"corners": {key: residual_core.native_report(logits, reader.native)
                                                for key, logits in corner.logits.items()},
                                   "late_geometry": corner.late_geometry, "zero_site_exact": zero}
                lanes[lane] = {"early_geometry": edited.source_geometry, "sites": sites}
            hosts[name] = lanes
        edges.append({"id": edge.id, "hosts": hosts})
    forwards = reader.calls - begin
    require(forwards == 1152 + (8 if support else 0), "one county's registered B1 budget did not reproduce")
    return {"id": case.id, "stock": stock, "edges": edges, "support": support, "forward_count": forwards}, counts


def load_native(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == NATIVE_HELPER, "pinned untouched native helper changed")
    native = ModuleType("_texas_propagation_native")
    native.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), native.__dict__)
    return native


def verify_stage(args, native):
    stage = args.stage_manifest.resolve().parent
    require(stage == Path(__file__).resolve().parent and args.protocol.resolve() == stage / "PROSPECT.md"
            and args.protocol_sha256 == PROTOCOL and native.owner_directory(stage),
            "native code and the fixed prospect must be in the same new protected stage")
    encoded = native.signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    rows = [line.split("  ") for line in encoded.splitlines()]
    members = {name: pin for pin, name in rows}
    require(len(rows) == len(members) and set(members) == STAGE_FILES and members["PROSPECT.md"] == PROTOCOL,
            "frozen native stage manifest does not match its exact file roster")
    for name, pin in members.items():
        require(not (stage / name).is_symlink(), "a committed stage member is not regular")
        native.signed(stage / name, pin, return_bytes=False)
    for module, pin in DEPENDENCIES:
        native.signed(Path(module.__file__), pin, return_bytes=False)
    return stage


def admit_source(issuance):
    require(issuance["study"] == "kam-census-texas-propagation-source-v1"
            and issuance["job_id"] == "54269179" and issuance["protocol_sha256"] == SOURCE_PROSPECT
            and issuance["stage_sha256"] == SOURCE_STAGE and issuance["geometry_pass"] is True
            and issuance["prior_roles_by_counties"] == [48, 24, 24, 24]
            and issuance["issued_families_by_target_row"] == [6]*4 and issuance["issued_views"] == 864
            and issuance["target_swaps"] == 864 and issuance["equal_target_swaps"] == 432
            and issuance["fixed_late_sites"] == list(SITES)
            and issuance["artifacts"] == {"propagation_wire_sha256": WIRE, "propagation_orientation_sha256": ORIENTATION}
            and issuance["old_confirmation_reserved_membership_only"] is True
            and all(issuance[key] is False for key in (
                "old_orientation_label_arrays_decoded", "old_confirmation_geometry_read",
                "old_confirmation_role_modified", "confirmation_model_inputs_opened_or_regenerated",
                "prediction_tape_opened", "individual_records_exported", "model_run")),
            "source-only proof does not authenticate the exact new role")


def admit_wire(args, native, stage):
    blind = stage / "propagation-worker"
    forbidden = ("owner", "propagation-owner", "confirmation-owner", "orientation.private.json",
                 "confirmation-worker", "reservation.private.json")
    require(args.issuance.resolve() == blind / "issuance.safe.json"
            and args.wire.resolve() == blind / "wire.private.json"
            and args.issuance_sha256 == ISSUANCE and args.wire_sha256 == WIRE
            and native.owner_directory(blind) and native.owner_directory(stage / "results")
            and all(not os.path.lexists(path / name) for path in (stage, blind) for name in forbidden),
            "exact separated worker role and output scope required")
    issuance = native.signed(args.issuance, ISSUANCE, owner_private=True)
    admit_source(json.loads(issuance, object_pairs_hook=native.unique_fields))
    raw = native.signed(args.wire, WIRE, owner_private=True)
    return shard_cases(validate_wire(json.loads(raw, object_pairs_hook=native.unique_fields)), args.shard_index)


def publish(native, output, metadata, records):
    require(not os.path.lexists(output), "propagation output already exists")
    partial = Path(mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    tape_pin = native.write_once(partial / TAPE_NAME, metadata | {"study": TAPE_STUDY, "records": records})
    receipt_pin = native.write_once(partial / RECEIPT_NAME,
                                   metadata | {"study": WORKER_STUDY, "score_tape_sha256": tape_pin})
    require(not os.path.lexists(output), "propagation output was unexpectedly created during sealing")
    os.rename(partial, output)
    return receipt_pin


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = load_native(args.native_helper)
    stage = verify_stage(args, native)
    cases = admit_wire(args, native, stage)
    supports, support_widths = support_cases(cases)
    job, array = native.scheduler_identity(args.shard_index, os.environ)
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000"
            and os.environ.get("SLURM_JOB_ACCOUNT", "") not in ("", "bala1s"),
            "registered non-Bala HPG allocation required")
    output = stage / "results" / f"propagation-{array}-{args.shard_index}"
    require(not os.path.lexists(output), "propagation output already exists before model loading")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "registered RTX BF16 reader runtime required")
    model = native.load_reader(native.admit_model(args.model_root))
    modules = {layer: model.model.layers[layer-1] for layer in LAYERS}
    reader = NativeReader(model, native, device="cuda", mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    records, aggregate = [], Counter()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for case in cases:
            record, counts = run_case(case, reader, modules, support=case.id in supports)
            records.append(record)
            aggregate.update(counts)
    require(len(records) == FAMILIES and reader.calls == CORE+SUPPORT and reader.heads == HEAD_SUPPORT
            and all(aggregate[key] == count for key, count in FIXED_FIDELITY.items())
            and 0 <= aggregate["zero_site_checks"] <= 2*1440
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "technical fidelity, runtime or registered count missing")
    meta = {"phase": "blind_propagation", "job_id": job, "array_job_id": array, "shard_index": args.shard_index,
            "families": FAMILIES, "views": VIEWS, "target_edges": TARGET_EDGES, "equal_edges": EQUAL_EDGES,
            "layers": list(LAYERS), "option_token_ids": list(CHOICES), "protocol_sha256": PROTOCOL,
            "stage_sha256": args.stage_sha256, "source_issuance_sha256": ISSUANCE, "source_wire_sha256": WIRE,
            "native_helper_sha256": NATIVE_HELPER, "precision": native.REFERENCE_PRECISION,
            "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
            "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "native_forward_count": reader.calls,
            "head_reprojection_count": reader.heads, "support_widths": support_widths, "fidelity": dict(aggregate),
            "owner_orientation_opened": False, "confirmation_opened": False, "hidden_states_serialized": False}
    return publish(native, output, meta, records)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "native-helper", "protocol", "stage-manifest", "model-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard-index", type=int, required=True, choices=SHARDS)
    try:
        pin = run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas blind propagation worker stopped ({type(error).__name__}).") from None
    print(pin, RECEIPT_NAME)


if __name__ == "__main__":
    main()
