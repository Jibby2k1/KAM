"""Run the frozen Flash edge comparison on outcome-blind WikiSQL test wires."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


STUDY = "kam-wikisql-official-test-held-flash-edges-v1"
STOCK_STUDY = "kam-wikisql-official-test-held-flash-stock-v1"
SEEDS = (731201, 731211, 731221)
HELD_CASES = 48
WORLDS, MIRRORS = 3, 2
LAYERS = tuple(range(32))
FLASH_ARMS = ("flash_removal", "flash_sham", "flash_background")
DEVELOPMENT_SHA256 = "c00bb2b9d1bacd0f92c36ccb5b7719b394b16b95ecd27af444beb491863c07e8"
PARENT_CODE_PINS = {
    "edge_bundle": "21e277e33435cc152b519d015bb982a938b8ca463548190d5e9a8008676f0084",
    "edge_read": "8956fc1c5e8d63f6c432798810d97cbfc55653b2acffed595dbcb53184cd444c",
    "preoption_patch": "069bd6cc1ff9a3b6d28746aa468894696c820b7296cd4059521ad2afed95f9b4",
    "residual_patch": "634fd87f33dd000aabf5a390e2d657b027f004a7010f286e816fb010f4a94496",
}


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def pinned_bytes(path, expected):
    data = path.read_bytes()
    if not is_digest(expected) or sha256(data).hexdigest() != expected:
        raise ValueError("a required frozen input does not match its SHA-256")
    return data


def verify_parent_code():
    from importlib import import_module

    for name, digest in PARENT_CODE_PINS.items():
        previous = import_module(name)
        pinned_bytes(Path(previous.__file__), digest)


def development_adapter(path, seed):
    receipt = json.loads(pinned_bytes(path, DEVELOPMENT_SHA256))
    contrast = receipt["contrasts"]
    flash = contrast["flash_removal_loss_beyond_sham"]["factual_and_changed"]
    protected = contrast["protected_restoration_gain_beyond_sham"]["factual_and_changed"]
    if (receipt["study"] != "kam-wikisql-evidence-edge-bundle-v1" or tuple(receipt["seeds"]) != SEEDS
            or flash["passes_held_site_gate"] is not True or protected["passes_held_site_gate"] is not False
            or flash["mean"] < 0.20 or flash["simultaneous_95_interval"][0] <= 0
            or min(flash["mean_by_seed"]) <= 0):
        raise ValueError("the frozen development comparison did not admit Flash removal alone")
    adapter = receipt["references_sha256_by_seed"][str(seed)]["adapter_sha256"]
    if not is_digest(adapter):
        raise ValueError("the matched development adapter fingerprint is missing")
    return adapter


def mirror_batch(case, world_index, device):
    pair = case["worlds"][world_index]
    tokens = torch.tensor(pair, dtype=torch.long, device=device)
    if tuple(tokens.shape) != (MIRRORS, case["width"]):
        raise ValueError("held input lost the exact two-order native batch shape")
    return tokens, torch.ones_like(tokens, dtype=torch.bool)


def clean_reference(cases, infer, margins, native_context, device):
    """Run all selected worlds in ordinary Flash before installing the hook."""
    projected, records = [], []
    with native_context():
        for case in cases:
            row, world_logits = {"id": case["id"], "width": case["width"], "worlds": []}, []
            for world_index in range(WORLDS):
                tokens, mask = mirror_batch(case, world_index, device)
                logits = infer(tokens, mask).detach().to("cpu", copy=True)
                row["worlds"].append(margins(logits))
                world_logits.append(logits)
            projected.append(world_logits)
            records.append(row)
    return projected, records


def replay_patched(cases, clean, stock_records, infer, hook, margins, exact, device, *, same_value_cases):
    """Measure three fixed removal arms and verify every stock against the clean pass."""
    records = []
    with hook.installed():
        for ordinal, (case, clean_worlds, stock_record) in enumerate(zip(cases, clean, stock_records, strict=True)):
            if (stock_record["id"] != case["id"] or stock_record["width"] != case["width"]
                    or len(clean_worlds) != WORLDS or len(stock_record["worlds"]) != WORLDS):
                raise ValueError("the independent stock pass lost its ordered case roster")
            record = {"id": case["id"], "width": case["width"], "worlds": []}
            for world_index, unhooked in enumerate(clean_worlds):
                tokens, mask = mirror_batch(case, world_index, device)

                def read(arm):
                    hook.set_run(case, arm)
                    return infer(tokens, mask).detach().to("cpu", copy=True)

                hooked = read("flash")
                raw = margins(hooked)
                if not exact(hooked, unhooked) or raw != stock_record["worlds"][world_index]:
                    raise ValueError("the hooked Flash stock did not preserve independent projection words and margins")
                if ordinal < same_value_cases:
                    unchanged = read("flash_self")
                    if set(hook.audit) != set(LAYERS) or any(value is not True for value in hook.audit.values()):
                        raise ValueError("same-value Flash replay did not visit and verify all layers")
                    if not exact(unchanged, unhooked):
                        raise ValueError("same-value Flash replay changed native projection words")
                world_outcome = {"margins": {"flash": raw}, "audit": {}}
                for arm in FLASH_ARMS:
                    world_outcome["margins"][arm] = margins(read(arm))
                    if set(hook.audit) != set(LAYERS):
                        raise ValueError("the frozen Flash edge edit did not visit all layers")
                    world_outcome["audit"][arm] = [hook.audit[layer] for layer in LAYERS]
                record["worlds"].append(world_outcome)
            records.append(record)
            print(f"Replayed held case {ordinal + 1}/{len(cases)}", flush=True)
    return records


def seal_full(stage, common, outcome, stock, technical, write):
    """Release both owner-private tapes together only after all hooks pass."""
    target = stage / f"held-flash-{common['seed']}"
    if target.exists() or target.is_symlink():
        raise ValueError("held output already exists")
    if len(outcome) != HELD_CASES or len(stock) != HELD_CASES:
        raise ValueError("the full sealed held denominator did not survive replay")
    seed = common["seed"]
    with TemporaryDirectory(prefix=".pending-held-flash-", dir=stage) as temporary:
        scratch = Path(temporary)
        reference = {"study": STOCK_STUDY, **common, "records": stock}
        path = scratch / f"held-flash-stock-{seed}.private.json"
        write(path, reference)
        stock_sha = sha256(path.read_bytes()).hexdigest()
        write(scratch / f"held-flash-{seed}.private.json",
              {"study": STUDY, "phase": "full", **common, **technical,
               "stock_reference_sha256": stock_sha, "records": outcome})
        scratch.rename(target)


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from materialize_held import CAPACITY_SHA256, MANIFEST, WORKER_GEOMETRY, WORKER_WIRE, load_worker
    from qualify_held import TOKENIZER

    os.umask(0o077)
    pinned_bytes(args.protocol, args.protocol_sha256)
    expected_adapter = development_adapter(args.development_receipt, args.seed)
    cases = load_worker(args.handoff, args.handoff_sha256)
    manifest = json.loads(pinned_bytes(args.handoff / MANIFEST, args.handoff_sha256))
    pinned_bytes(args.root / "model" / "tokenizer.json", TOKENIZER)
    verify_parent_code()

    from edge_bundle import EvidenceAttention
    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from native_intervene import exact_logits, raw_margins
    from residual_patch import owner_directory, write_json

    owner_directory(args.stage)
    array_index = SEEDS.index(args.seed)
    slurm_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    if slurm_index is not None and int(slurm_index) != array_index:
        raise ValueError("held job array assignment and fit seed differ")
    if not torch.cuda.is_available():
        raise ValueError("the held native Flash run requires its registered HPG GPU")
    if args.canary:
        cases = [min(cases, key=lambda row: row["width"]), max(cases, key=lambda row: row["width"])]
        if cases[0]["id"] == cases[1]["id"]:
            raise ValueError("held smoke requires two different sealed widths")
        target = args.stage / f"held-flash-canary-{args.seed}.safe.json"
    else:
        target = args.stage / f"held-flash-{args.seed}"
    if target.exists() or target.is_symlink():
        raise ValueError("held output already exists")
    same_value_cases = len(cases) if args.canary else 1
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")), EvidenceAttention,
            position_train=True)
        source_adapter = identity["source_checkpoint_sha256"]
        if adapter != expected_adapter or not is_digest(source_adapter):
            raise ValueError("held model does not bind to the historical matched checkpoint")
        # Same A/B rows, precision, and readout helper as the development run.
        # The registered tokenizer binds A and B to vocabulary rows 32 and 33.
        answer_rows = model.lm_head.weight[32:34]
        if not exact_logits(projection, answer_rows):
            raise ValueError("the Flash reader did not use the fixed public A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_flash():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        clean, stock = clean_reference(cases, infer, raw_margins, native_flash, "cuda")
        records = replay_patched(cases, clean, stock, infer, hook, raw_margins, exact_logits, "cuda",
                                 same_value_cases=same_value_cases)
    common = {"seed": args.seed, "array_index": array_index, "job_id": os.environ.get("SLURM_JOB_ID"),
              "paired_components": len(cases), "source_capacity_sha256": CAPACITY_SHA256,
              "handoff_sha256": args.handoff_sha256, "wire_sha256": manifest["files_sha256"][WORKER_WIRE],
              "geometry_sha256": manifest["files_sha256"][WORKER_GEOMETRY],
              "development_receipt_sha256": DEVELOPMENT_SHA256, "protocol_sha256": args.protocol_sha256,
              "adapter_sha256": adapter, "source_checkpoint_sha256": source_adapter,
              "worlds_per_case": WORLDS, "mirrors_per_world": MIRRORS}
    technical = {"stock_logits_exact": True, "stock_margins_exact": True,
                 "same_value_replay_exact": True, "same_value_replay_components": same_value_cases,
                 "layers": LAYERS}
    if args.canary:
        write_json(target, {"study": STUDY, "phase": "canary", **common, **technical, "outcomes_exported": False})
    else:
        seal_full(args.stage, common, records, stock, technical, write_json)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "handoff", "protocol", "development-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("handoff-sha256", "protocol-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
