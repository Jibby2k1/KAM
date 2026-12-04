"""Replay stock WikiSQL head geometry at the endpoint, its exact parent and untouched Llama."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import reduce_head_geometry as endpoint_receipt
import run_head_geometry as original
from parameter_geometry import load_prior_adapter
from parameter_geometry_cpu import PINS, TRAINING_IDENTITY, parameter_fingerprint


STUDY = "kam-wikisql-head-origin-stock-worker-v1"
SEEDS, LAYERS, HEAD_LAYOUT = original.SEEDS, original.LAYERS, original.HEAD_LAYOUT
HELD = original.stock_mass.held
PAIRS = HELD.HELD_CASES
ROLES = ("endpoint", "parent", "untouched")
ORIGINAL_SHA256 = "5d5a955c8de068ee4d96056f6dd3f09df23b0be7b8906e0814aa82bad34a2f41"
ORIGIN_PROTOCOL_SHA256 = "b75774ffc56d749ee2abe736d0ed8b9b3dafb7719323f021644bf7067bec9975"
BASE_ROLE = "untouched"
ADAPTER_LAYERS = (7, 15, 23, 31)
TOKENIZER_SHA256 = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distinct_kv_share(energy, *, kv_heads=HEAD_LAYOUT[1]):
    """Return each block's largest distinct-KV pair share, using zero at zero dose."""
    require(len(energy) > 0 and type(kv_heads) is int and kv_heads > 1,
            "pair concentration needs blocks and at least two KV groups")
    shares = []
    for row in energy:
        count = len(row)
        require(count >= kv_heads and count % kv_heads == 0 and all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0. for value in row
        ), "head energy requires finite nonnegative data on the exact KV groups")
        per_group = count // kv_heads
        maxima = sorted(max(row[i:i + per_group]) for i in range(0, count, per_group))
        total = math.fsum(row)
        shares.append(math.fsum(maxima[-2:]) / total if total else 0.)
    return shares


def summarize_profiles(records, aggregate):
    layer_rows = [distinct_kv_share(row["projected_energy"]) for row in records]
    by_layer = list(zip(*layer_rows, strict=True))
    positive = [sum(value > 0. for value in layer) for layer in by_layer]
    return {
        "aggregate_projected_energy": aggregate["projected_energy"].tolist(),
        "aggregate_source_mass": aggregate["source_mass"].tolist(),
        "mean_distinct_kv_top_two_energy_share_by_block": [
            math.fsum(layer) / len(layer) for layer in by_layer
        ],
        "positive_family_energy_count_by_block": positive,
        "zero_family_energy_count_by_block": [len(records) - count for count in positive],
    }


def replay_families(cases, infer, hook, margins, exact, native_context, device, *, archived_margins=None):
    """Run only stock through the model; the hook's alternate reads never leave its scope."""
    clean, old = HELD.clean_reference(cases, infer, margins, native_context, device)
    signed = original.stock_mass.development.signed_margin_words
    if archived_margins is not None:
        for row, archived in zip(old, archived_margins, strict=True):
            require([signed(pair) for pair in row["worlds"]] == archived,
                    "endpoint failed exact native historical stock margin parity")
    rows, total = [], None
    with native_context(), hook.installed():
        for case, clean_worlds, clean_row in zip(cases, clean, old, strict=True):
            family = None
            for world, (plain, plain_margin) in enumerate(zip(clean_worlds, clean_row["worlds"], strict=True)):
                tokens, mask = HELD.mirror_batch(case, world, device)
                hook.set_run(case)
                observed = infer(tokens, mask).detach().to(device="cpu", copy=True)
                require(exact(plain, observed) and signed(margins(observed)) == signed(plain_margin),
                        "the stock observer changed native A/B or signed margin words")
                family = original.profile_add(family, hook.world_profile())
            means = tuple(tensor.div_(HELD.WORLDS) for tensor in family)
            total = original.profile_add(total, means)
            rows.append({"id": case["id"], "projected_energy": means[0].cpu().tolist(),
                         "source_mass": means[1].cpu().tolist()})
    require(bool(rows) and len({row["id"] for row in rows}) == len(rows), "anonymous family roster is empty or repeats")
    aggregate = {name: values.div_(len(rows)).cpu() for name, values in zip(original.FIELDS, total, strict=True)}
    return rows, aggregate


def verify_endpoint_aggregate(measured, expected, exact):
    require(set(measured) == set(expected) == set(original.FIELDS), "historical endpoint aggregate field set changed")
    for name in original.FIELDS:
        represented = measured[name]
        previous = torch.tensor(expected[name], dtype=torch.float64)
        require(represented.dtype == torch.float64 and torch.isfinite(represented).all()
                and exact(represented, previous), "an endpoint stock geometry aggregate differs from the archived FP64 words")


def admission(args):
    from source_geometry import load_worker

    require(args.origin_protocol_sha256 == ORIGIN_PROTOCOL_SHA256, "expected the frozen head origin protocol")
    HELD.pinned_bytes(args.origin_protocol, ORIGIN_PROTOCOL_SHA256)
    HELD.pinned_bytes(Path(original.__file__), ORIGINAL_SHA256)
    original.check_held_gate(endpoint_receipt.authenticated(args.held_half_receipt, original.HELD_HALF_SHA256))
    selection = endpoint_receipt.authenticated(args.head_selection, args.head_selection_sha256)
    require(selection["study"] == "kam-wikisql-development-head-mask-selection-v1"
            and all(selection[k] == v for k, v in endpoint_receipt.PINS.items())
            and args.geometry_manifest_sha256 == selection["geometry_manifest_sha256"]
            and set(selection["fit_receipts"]) == set(map(str, SEEDS))
            and all(selection["fit_receipts"][str(seed)]["adapter_sha256"] == PINS[seed].endpoint_file for seed in SEEDS),
            "head selection did not seal the same source and three original endpoint fits")
    development = endpoint_receipt.authenticated(args.development_receipt, original.stock_mass.DEVELOPMENT_SHA256)
    require(development["study"] == "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            and development["nominee"] == "9-16" and development["bands"]["9-16"]["gate"]["passes"] is True
            and development["sources_paired"] == PAIRS and tuple(development["fixed_seeds"]) == SEEDS,
            "the development source is not the registered stock-only development geometry")
    geometry, cases = load_worker(args.geometry_stage, args.geometry_manifest_sha256, args.wire)
    require(len(cases) == PAIRS and geometry["protocol_sha256"] == original.stock_mass.PROTOCOL_SHA256
            and geometry["development_receipt_sha256"] == original.stock_mass.DEVELOPMENT_SHA256
            and geometry["strict_layout_sha256"] == development["layout_manifest_sha256"]
            and geometry["wire_sha256"] == development["layout_wire_sha256"]
            and geometry["boundary_receipt_sha256"] == development["boundary_sha256"]
            and development["tokenizer_sha256"] == TOKENIZER_SHA256,
            "the prior anonymous source geometry, wire or tokenizer changed")
    HELD.pinned_bytes(args.root / "model" / "tokenizer.json", TOKENIZER_SHA256)
    pins = {
        "origin_protocol_sha256": args.origin_protocol_sha256,
        "geometry_manifest_sha256": args.geometry_manifest_sha256, "wire_sha256": geometry["wire_sha256"],
        "roster_sha256": geometry["roster_sha256"], "head_selection_sha256": args.head_selection_sha256,
        "development_receipt_sha256": original.stock_mass.DEVELOPMENT_SHA256,
        "held_half_receipt_sha256": original.HELD_HALF_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
        "model_manifest_sha256": sha256((args.root / "model-sha256.txt").read_bytes()).hexdigest(),
    }
    return cases, selection, development, pins


def historical_endpoint(args, seed, cases, selection, development):
    from native_intervene import read_json
    from residual_patch import owner_directory

    commitment = selection["fit_receipts"][str(seed)]
    report = endpoint_receipt.authenticated(args.endpoint_geometry, commitment["sha256"])
    endpoint_receipt.admit(report, seed, commitment["job_id"], development, canary=False)
    require(report["adapter_sha256"] == PINS[seed].endpoint_file
            and report["source_checkpoint_sha256"] == PINS[seed].parent_file
            and HELD.development_adapter(args.edge_development_receipt, seed) == PINS[seed].endpoint_file,
            "the archived head profile does not match the exact endpoint and parent checkpoint pins")
    owner_directory(args.archived_band_tape.parent)
    stock, pin = read_json(args.archived_band_tape, private=True)
    require(pin == development["worker_tape_sha256_by_seed"][str(seed)], "historical endpoint stock tape failed its seal")
    archived = original.stock_mass.admit_archived_stock(stock, cases, seed, PINS[seed].endpoint_file,
                                                       PINS[seed].parent_file, development)
    return report, archived, commitment["sha256"]


def read_matched_adapters(root, source, work, seed):
    from kam_adapter_preservation import digest, model_identity

    pins = PINS[seed]
    path = work / f"position-adapter-{seed}-endpoint.pt"
    receipt = json.loads((work / f"position-train-{seed}-endpoint.json").read_bytes())
    require(digest(path) == pins.endpoint_file == receipt["adapter_sha256"],
            "endpoint file or training receipt failed its checkpoint pin")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    expected = TRAINING_IDENTITY | {"seed": seed, "source_checkpoint_sha256": pins.parent_file,
                                   "initial_adapter_sha256": pins.parent_parameters}
    require(saved["step"] == expected["steps"] and all(identity.get(k) == v for k, v in expected.items())
            and all(receipt.get(k) == v for k, v in identity.items())
            and receipt["parameter_sha256"] == pins.endpoint_parameters,
            "the endpoint continuation identity differs from its registered matched parent")
    parent, parent_sha = load_prior_adapter(source, seed, identity)
    training = json.loads((source / f"train-{seed}-top4-linear.json").read_bytes())
    lineage = training["identity"]
    require(parent_sha == pins.parent_file and (lineage["model"], lineage["revision"]) == model_identity(root)[:2]
            and lineage["model_fingerprints"] == (root / "model-sha256.txt").read_text()
            and tuple(lineage["layers"]) == ADAPTER_LAYERS
            and (lineage["seed"], lineage["arm"], lineage["parameters"]) == (seed, "top4-linear", expected["parameters"])
            and training["history"][-1]["step"] == 256,
            "the original live-token parent does not bind its registered backbone and adapter layout")
    require(parameter_fingerprint(saved["adapter"]) == pins.endpoint_parameters
            and parameter_fingerprint(parent) == pins.parent_parameters, "matched saved adapter tensors differ from their seals")
    return {"endpoint": saved["adapter"], "parent": parent}


def checkpoint_identities(seed, roles):
    pins = PINS[seed] if seed is not None else None
    return {role: {
        "checkpoint_sha256": None if role == BASE_ROLE else getattr(pins, f"{role}_file"),
        "parameter_sha256": None if role == BASE_ROLE else getattr(pins, f"{role}_parameters"),
    } for role in roles}


def canary_authority(args, pins, selection):
    canary = endpoint_receipt.authenticated(args.canary_receipt, args.canary_receipt_sha256)
    expected = {
        "study": STUDY, "phase": "canary", "seed": SEEDS[0], "array_index": None, "paired_components": 2,
        "checkpoint_identities": checkpoint_identities(SEEDS[0], ROLES), "stock_logits_exact": True,
        "stock_margins_exact": True, "archive_endpoint_margins_exact": True,
        "archive_endpoint_aggregate_exact": False, "archived_aggregate_fields": [],
        "held_worlds_accessed": False, "outcomes_exported": False,
        "layers": [layer + 1 for layer in LAYERS], "query_heads": HEAD_LAYOUT[0], "kv_heads": HEAD_LAYOUT[1],
        "head_dimension": HEAD_LAYOUT[2], "worlds_per_case": HELD.WORLDS, "mirrors_per_world": HELD.MIRRORS,
        "endpoint_geometry_sha256": selection["fit_receipts"][str(SEEDS[0])]["sha256"],
    }
    require(all(canary.get(k) == v for k, v in (expected | pins).items())
            and canary["job_id"].isdecimal() and int(canary["job_id"]) > 0
            and canary["job_id"] != os.environ.get("SLURM_JOB_ID") and len(canary["canary_widths"]) == 2
            and 0 < canary["canary_widths"][0] < canary["canary_widths"][1],
            "the sealed baseline canary did not cover the same source/backbone and all conditions")


def native_experiment(args, cases, roles, archived_margins):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_long_sparse import InferenceStack
    from eval_kam_pretrained import next_logits
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import GPU, fingerprint
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins

    require(torch.cuda.is_available() and torch.cuda.get_device_name() == GPU
            and torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32,
            "head origin requires the original RTX PRO 6000 and highest FP32 without TF32")
    model, tokenizer = load_registered_model(args.root)
    require(tuple(layers_for(model)) == ADAPTER_LAYERS and tokenizer.encode("A", add_special_tokens=False) == [32]
            and tokenizer.encode("B", add_special_tokens=False) == [33] and model.lm_head.bias is None,
            "the native adapter layout or A/B projection changed")
    alphabet = model.lm_head.weight.index_select(0, torch.tensor([32, 33], device="cuda"))
    require(exact_logits(alphabet, model.lm_head.weight[32:34]), "the shared projection is not the native A/B pair")

    def native_context():
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

    def run_stock(stack, archived=None):
        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=alphabet)[0]

        hook = original.attention_type(WindowAttention)(model)
        return replay_families(cases, infer, hook, raw_margins, exact_logits, native_context,
                               "cuda", archived_margins=archived)

    observations = {}
    if roles != (BASE_ROLE,):
        states = read_matched_adapters(args.root, args.source, args.work, args.seed)
        trained = InferenceStack(model, args.seed, "top4-linear")
        trained.backend("sparse")
        try:
            for role, state in states.items():
                trained.modules.load_state_dict(state, strict=True)
                seal = checkpoint_identities(args.seed, (role,))[role]["parameter_sha256"]
                require(fingerprint(trained.modules.state_dict()) == seal, "the loaded adapter parameters changed")
                observations[role] = run_stock(trained, archived_margins if role == "endpoint" else None)
                require(fingerprint(trained.modules.state_dict()) == seal, "the stock observation altered adapter parameters")
        finally:
            trained.close()
    if BASE_ROLE in roles:
        untouched = InferenceStack(model, 0, "pretrained")
        require(not untouched.modules and not untouched.handles, "untouched Llama must have no installed adapters")
        observations[BASE_ROLE] = run_stock(untouched)
    return observations


def write_result(args, identity, records, safe):
    from source_geometry import write as write_owner_file

    if args.phase == "canary":
        destination = args.stage / "head-origin-canary.safe.json"
        with TemporaryDirectory(prefix=".pending-head-origin-", dir=args.stage) as tmp:
            path = Path(tmp) / destination.name
            write_owner_file(path, safe)
            os.link(path, destination)
        return
    name = f"head-origin-fit-{args.seed}" if args.phase == "fit" else "head-origin-base"
    with TemporaryDirectory(prefix=".pending-head-origin-", dir=args.stage) as tmp:
        publish = Path(tmp) / name
        publish.mkdir(mode=0o700)
        path = publish / "families.private.json"
        digest = write_owner_file(path, identity | {"records": records})
        write_owner_file(publish / "receipt.safe.json", safe | {"family_tape_sha256": digest})
        os.rename(publish, args.stage / name)


def run(args):
    from native_intervene import exact_logits
    from residual_patch import owner_directory

    os.umask(0o077)
    owner_directory(args.stage)
    require(args.seed in SEEDS if args.phase == "fit" else
            args.seed == SEEDS[0] if args.phase == "canary" else args.seed is None,
            "a fit or canary needs its registered seed; base uses no seed")
    roles = ROLES if args.phase == "canary" else ROLES[:2] if args.phase == "fit" else (BASE_ROLE,)
    job = os.environ.get("SLURM_JOB_ID", "")
    index = SEEDS.index(args.seed) if args.phase == "fit" else None
    array = os.environ.get("SLURM_ARRAY_TASK_ID")
    require(job.isdecimal() and int(job) > 0 and (array == str(index) if index is not None else array is None),
            "the stock geometry job and array do not match the registered phase")
    output = (f"head-origin-fit-{args.seed}" if args.phase == "fit" else "head-origin-base"
              if args.phase == "base" else "head-origin-canary.safe.json")
    require(not (args.stage / output).exists() and not (args.stage / output).is_symlink(), "the stock geometry output exists")
    cases, selection, development, pins = admission(args)
    if args.phase != "canary":
        canary_authority(args, pins, selection)
    report = archived = endpoint_pin = None
    if BASE_ROLE != roles[0]:
        report, archived, endpoint_pin = historical_endpoint(args, args.seed, cases, selection, development)
    if args.phase == "canary":
        indices = [min(range(len(cases)), key=lambda i: cases[i]["width"]),
                   max(range(len(cases)), key=lambda i: cases[i]["width"])]
        cases, archived = [cases[i] for i in indices], [archived[i] for i in indices]
        require(cases[0]["width"] < cases[1]["width"], "the source canary must have distinct minimum and maximum widths")
    with torch.inference_mode():
        measured = native_experiment(args, cases, roles, archived)
    full_endpoint = args.phase == "fit"
    if full_endpoint:
        verify_endpoint_aggregate(measured["endpoint"][1], report["profiles"], exact_logits)
    rows = {role: measurements[0] for role, measurements in measured.items()}
    require(tuple(rows) == roles and all([item["id"] for item in role_rows] == [case["id"] for case in cases]
                                         for role_rows in rows.values()), "the stock roles lost the common anonymous roster")
    identity = {
        "study": STUDY, "phase": args.phase, "seed": args.seed, "array_index": index, "job_id": job,
        "paired_components": len(cases), "layers": [layer + 1 for layer in LAYERS],
        "query_heads": HEAD_LAYOUT[0], "kv_heads": HEAD_LAYOUT[1], "head_dimension": HEAD_LAYOUT[2],
        "worlds_per_case": HELD.WORLDS, "mirrors_per_world": HELD.MIRRORS,
        "checkpoint_identities": checkpoint_identities(args.seed, roles), **pins,
    }
    safe = identity | {
        "stock_logits_exact": True, "stock_margins_exact": True, "archive_endpoint_margins_exact": archived is not None,
        "archive_endpoint_aggregate_exact": full_endpoint,
        "archived_aggregate_fields": list(original.FIELDS) if full_endpoint else [],
        "held_worlds_accessed": False, "outcomes_exported": False,
    }
    if args.phase == "canary":
        safe |= {"canary_widths": [case["width"] for case in cases], "endpoint_geometry_sha256": endpoint_pin}
    else:
        safe |= {"profiles_summary": {role: summarize_profiles(role_rows, measured[role][1])
                                       for role, role_rows in rows.items()},
                 "canary_receipt_sha256": args.canary_receipt_sha256}
        if full_endpoint:
            safe["endpoint_geometry_sha256"] = endpoint_pin
    write_result(args, identity, rows, safe)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("canary", "fit", "base"))
    for name in ("root", "stage", "origin-protocol", "geometry-stage", "wire",
                 "development-receipt", "held-half-receipt", "head-selection"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("origin-protocol-sha256", "geometry-manifest-sha256", "head-selection-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("source", "work", "endpoint-geometry", "archived-band-tape",
                 "edge-development-receipt", "canary-receipt"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--canary-receipt-sha256")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.phase != "base" and any(getattr(args, name) is None for name in
                                  ("source", "work", "endpoint_geometry", "archived_band_tape", "edge_development_receipt")):
        parser.error("the endpoint and parent require their original checkpoint and stock geometry authorities")
    if args.phase != "canary" and (args.canary_receipt is None or not HELD.is_digest(args.canary_receipt_sha256)):
        parser.error("a full-role run requires the independently sealed native canary")
    run(args)


if __name__ == "__main__":
    main()
