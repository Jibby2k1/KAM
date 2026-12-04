"""Blind native worker for the independent Texas layer-8 replication."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import ModuleType

import torch

import matched_source_dose
import span_exchange
import up_exchange
import residual_core
import wire_contract
from residual_core import HOSTS, LAYERS, PRIMARY_LAYER, SITES, RowExchange, native_report, plan_equal_dose, require
from wire_contract import validate_wire


NATIVE_HELPER_SHA256 = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
WORKER_STUDY = "kam-census-texas-layer8-replication-worker-v1"
TAPE_STUDY = "kam-census-texas-layer8-replication-private-v1"
SOURCE_STUDY = "kam-census-texas-layer8-replication-source-v1"
SOURCE_ISSUANCE = "240159d9d52c94a86af084c68abe0810d8e7fc156d3536234269f1009080e970"
REPLICATION_WIRE = "d1ae275c263552f21deb4a300fb500511f9bb5422d341410b39fb28f52e8b082"
SOURCE_JOB = "54265381"
SOURCE_STAGE_SHA256 = "4654186d6f805db6e3a7f279fae48b1b684c7e7967a3eeabba21b1df27dbff86"
SUPPORTED_FILES = {"PROSPECT.md", "residual_core.py", "wire_contract.py", "residual_worker.py", "fixture_residual.py"}
FAMILIES, VIEWS, HIDDEN = 24, 864, 4096
MAIN_FORWARDS, SUPPORT_FORWARDS = 8_640, 8
DEPENDENCIES = (
    (matched_source_dose, "243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5"),
    (span_exchange, "9b9ba2b42524246fb2df1b51de3d894163c01800ac6b272709622f8b53d5991a"),
    (up_exchange, "7d982681f013fe6656c06064240b5ea441c8bd38acb48784e5eb9f0ac1975a9c"),
)


class NativeReader:
    def __init__(self, model, native, *, device, mixed_precision):
        self.model, self.native = model, native
        self.device, self.mixed_precision = device, mixed_precision
        self.calls = 0

    def __call__(self, tokens, *, keep_final=False):
        captures = []

        def save(_module, inputs):
            require(len(inputs) == 1 and inputs[0].ndim == 2 and inputs[0].shape[0] == 1
                    and inputs[0].dtype == torch.bfloat16 and not captures, "unexpected native final-word projection")
            captures.append(inputs[0].clone())

        handle = self.model.lm_head.register_forward_pre_hook(save) if keep_final else None
        try:
            values = self.native.checked_logits(self.native.b1_last_logits(self.model, tokens, device=self.device,
                                                                            mixed_precision=self.mixed_precision))
        finally:
            if handle is not None:
                handle.remove()
        require(len(captures) == int(keep_final), "native readout row not observed")
        self.calls += 1
        return values, captures[0] if keep_final else None

    def reproject(self, native_row):
        with torch.inference_mode(), self.mixed_precision():
            projection = self.model.lm_head(native_row)
        require(projection.dtype == torch.bfloat16 and projection.shape == (1, self.native.VOCABULARY),
                "native donor readout projection shape or dtype changed")
        return self.native.checked_logits(projection[0].float())


def support_cases(cases):
    lower = min(cases, key=lambda case: (case.width, case.id))
    upper = max(cases, key=lambda case: (case.width, case.id))
    require(lower.id != upper.id, "two independent width-extreme support counties are required")
    return {lower.id, upper.id}, [lower.width, upper.width]


@torch.inference_mode()
def run_case(case, reader, modules, native, *, hidden=HIDDEN, support=False):
    """Run a single authenticated discovery county, returning score scalars only."""
    exchange = RowExchange(modules, case.row_spans, hidden)
    banks, stock, support_logits = {}, {}, {}
    start_calls = reader.calls
    support_edge = min((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id)
    support_ids = {support_edge.left, support_edge.right} if support else set()
    for identity, tokens in case.views.items():
        with exchange.installed(case.width) as captured:
            scores, row = reader(tokens, keep_final=identity in support_ids)
        banks[identity] = captured
        stock[identity] = native_report(scores, native)
        if identity in support_ids:
            support_logits[identity] = scores, row

    def edit(depth, identity, slots, issued):
        snapshot = banks[identity][depth]
        with exchange.installed(case.width, depth=depth, host=snapshot, slots=slots, words=issued) as audits:
            score, _ = reader(case.views[identity])
        return score, audits[depth]

    def result(depth, identity, slots, issued):
        score, audit = edit(depth, identity, slots, issued)
        return {"score": native_report(score, native), "audit": audit}

    def test_support():
        for identity, (values, final) in support_logits.items():
            plain, _ = reader(case.views[identity])
            require(native.same_words(plain, values) and native.same_words(reader.reproject(final), values),
                    "unhooked stock or donor readout-site positive control changed native vocabulary words")
            for depth in LAYERS:
                own = exchange.selected(banks[identity][depth], (case.target_row,))
                replay, audit = edit(depth, identity, (case.target_row,), own)
                require(native.same_words(replay, values) and audit["changed_rows"] == 0 and audit["frobenius"] == 0.,
                        "native source self-copy altered stock or represented row words")

    if support:
        require(set(support_logits) == support_ids, "missing fixed support edge endpoints")
        test_support()

    output = []
    for edge in case.edges:
        endpoints = dict(zip(HOSTS, (edge.left, edge.right), strict=True))
        opposite = dict(zip(HOSTS, reversed((edge.left, edge.right)), strict=True))
        entry = {"id": edge.id, "literal": {}, "matched_8": None}
        if edge.kind == "target_swap":
            other = next(slot for slot in edge.changed if slot != case.target_row)
            sites = dict(zip(SITES, ((case.target_row,), (other,)), strict=True))
            rays = {
                host: {name: (exchange.selected(banks[endpoints[host]][PRIMARY_LAYER], slots),
                              exchange.selected(banks[opposite[host]][PRIMARY_LAYER], slots))
                       for name, slots in sites.items()} for host in HOSTS
            }
            dose = plan_equal_dose(rays)
            lane = {"eligible": dose.eligible, "target_frobenius": dose.target_frobenius,
                    "reason": dose.reason, "planned": dose.summaries, "issued": None}
            if dose.eligible:
                lane["issued"] = {
                    host: {name: result(PRIMARY_LAYER, endpoints[host], slots, dose.specs[host][name])
                           for name, slots in sites.items()} for host in HOSTS
                }
                for host, arms in lane["issued"].items():
                    for name, entry_audit in arms.items():
                        planned = dose.summaries[host][name]["frobenius"]
                        realized = entry_audit["audit"]["frobenius"]
                        require(abs(planned-realized) <= 1e-12*max(1., planned), "issued matched dose differs from preflight")
            entry["matched_8"] = lane
        else:
            sites = {"combined_nontarget": edge.changed}

        for depth in LAYERS:
            entry["literal"][str(depth)] = {}
            for host in HOSTS:
                entry["literal"][str(depth)][host] = {
                    name: result(depth, endpoints[host], slots, exchange.selected(banks[opposite[host]][depth], slots))
                    for name, slots in sites.items()
                }
        output.append(entry)
    forwards = reader.calls - start_calls
    expected = 36 + len(LAYERS)*(36*4+18*2) + 4*sum(
        row["matched_8"] is not None and row["matched_8"]["eligible"] for row in output) + (2*(1+len(LAYERS)) if support else 0)
    require(forwards == expected, "native forward count differs from registered legal writes")
    return {"id": case.id, "stock": [{"id": identifier, "score": score} for identifier, score in stock.items()],
            "edges": output, "support": support, "forward_count": forwards}


def load_native(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == NATIVE_HELPER_SHA256, "original native scorer helper changed")
    native = ModuleType("_texas_discovery_native")
    native.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), native.__dict__)
    return native


def verify_stage(args, native):
    root = args.stage_manifest.resolve().parent
    lines = native.signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict").splitlines()
    members = {}
    for line in lines:
        pin, name = line.split("  ")
        require(name not in members and name not in ("", ".", "..") and Path(name).name == name
                and (root / name).is_file() and not (root / name).is_symlink(), "invalid native source manifest member")
        native.signed(root / name, pin, return_bytes=False)
        members[name] = pin
    require(all(Path(module.__file__).resolve().parent == root for module in (residual_core, wire_contract))
            and Path(__file__).resolve().parent == root and args.protocol.resolve() == root / "PROSPECT.md"
            and SUPPORTED_FILES.issubset(members) and members[args.protocol.name] == args.protocol_sha256,
            "stage does not bind its frozen native prospect and inputs")
    for module, expected in DEPENDENCIES:
        native.signed(Path(module.__file__), expected, return_bytes=False)


def admit_wire(args, native):
    stage = args.stage_manifest.resolve().parent
    blind = stage / "replication-worker"
    forbidden = ("owner", "replication-owner", "discovery-owner", "orientation.private.json", "confirmation-owner",
                 "reservation.private.json", "confirmation-worker")
    require(args.issuance_sha256 == SOURCE_ISSUANCE and args.wire_sha256 == REPLICATION_WIRE
            and args.wire.resolve() == blind / "wire.private.json" and args.issuance.resolve() == blind / "issuance.safe.json"
            and native.owner_directory(blind)
            and all(not os.path.lexists(path / name) for path in (stage, blind) for name in forbidden)
            and native.owner_directory(args.output_dir.parent) and not os.path.lexists(args.output_dir),
            "native worker requires separated replication wire and fresh owner output")
    source = json.loads(native.signed(args.issuance, args.issuance_sha256), object_pairs_hook=native.unique_fields)
    require(source["study"] == SOURCE_STUDY and source["job_id"] == SOURCE_JOB
            and source["stage_sha256"] == SOURCE_STAGE_SHA256 and source["geometry_pass"] is True
            and source["reserved_counts"] == [48, 24, 24] and source["families_by_position"] == [6]*4
            and source["model_views_issued"] == VIEWS and source["target_swap_pairs_issued"] == 864
            and source["equal_target_swap_pairs_issued"] == 432 and source["confirmation_opened_or_regenerated"] is False
            and source["old_confirmation_role_modified"] is False and source["prediction_tape_opened"] is False
            and source["model_run"] is False and source["artifacts"]["replication_wire_sha256"] == args.wire_sha256,
            "unsealed, incomplete, or confirmation-bearing replication authorization")
    raw = native.signed(args.wire, args.wire_sha256, owner_private=True)
    return validate_wire(json.loads(raw, object_pairs_hook=native.unique_fields))


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = load_native(args.native_helper)
    verify_stage(args, native)
    cases = admit_wire(args, native)
    supports, support_widths = support_cases(cases)
    job = os.environ.get("SLURM_JOB_ID", "")
    require(re.fullmatch(r"[1-9][0-9]*", job) and "SLURM_ARRAY_TASK_ID" not in os.environ,
            "require one verified non-array native discovery job")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "registered non-Bala RTX reader runtime required")
    model = native.load_reader(native.admit_model(args.model_root))
    modules = {layer: model.model.layers[layer-1] for layer in LAYERS}
    reader = NativeReader(model, native, device="cuda", mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records = [run_case(case, reader, modules, native, support=case.id in supports) for case in cases]
    require(len(records) == FAMILIES and native.native_precision(torch) == native.REFERENCE_PRECISION
            and reader.calls == sum(row["forward_count"] for row in records)
            and reader.calls <= MAIN_FORWARDS + SUPPORT_FORWARDS, "unregistered study forward count or native runtime")
    metadata = {"job_id": job, "phase": "blind_replication_layer8", "families": FAMILIES, "views": VIEWS,
                "layers": list(LAYERS), "primary_layer": PRIMARY_LAYER, "option_token_ids": [362, 426, 356],
                "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
                "source_issuance_sha256": args.issuance_sha256, "source_wire_sha256": args.wire_sha256,
                "native_helper_sha256": NATIVE_HELPER_SHA256, "precision": native.REFERENCE_PRECISION,
                "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
                "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                "native_forward_count": reader.calls, "support_widths": support_widths,
                "support_native_scores_exact": True, "support_self_copy_exact": True, "support_readout_donor_exact": True,
                "owner_orientation_opened": False, "confirmation_opened": False, "hidden_states_serialized": False}
    args.output_dir.mkdir(mode=0o700)
    sealed = native.write_once(args.output_dir / "layer8-replication.private.json",
                              metadata | {"study": TAPE_STUDY, "records": records})
    return native.write_once(args.output_dir / "layer8-worker.safe.json",
                             metadata | {"study": WORKER_STUDY, "score_tape_sha256": sealed})


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "native-helper", "protocol", "stage-manifest", "model-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    try:
        pin = run(parser.parse_args())
    except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas residual discovery worker stopped ({type(error).__name__}).") from None
    print(pin, "layer8-worker.safe.json")


if __name__ == "__main__":
    main()
