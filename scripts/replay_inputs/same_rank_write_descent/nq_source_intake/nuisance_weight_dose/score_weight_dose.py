"""Replay and score one frozen NQ route with six exact sealed BF16 up maps."""

from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

import development_score as archived_score
import development_seal
import native_learning
import native_objective
import native_rank_commission as native_stage
import commission_training_roles
from route_control import half_branch

import scoring_role as custody


ACCOUNTS = ("joel.harley", "uf-dsi")
ROUTES, SEEDS = native_learning.ROUTES, native_learning.SEEDS
SLOTS = tuple((seed, route) for seed in SEEDS for route in ROUTES)
EDITS = tuple(f"{direction}-{sign}" for direction in ("full", "protected", "sham") for sign in ("plus", "minus"))
PHYSICS_PROTOCOL = "31a6e65975ca3ece18e5956b045c0b46609ac2ce3a3fa575c4f7f275949244c6"
WEIGHT_TAPE = "e0ff94b28ef386fcd44aeed39c79026bbf4ae8b51c57c543211a4f54ca4f646d"
PHYSICS_STUDY = "kam-nq-evidence-specific-weight-geometry-v1"
ENGINEERING = "kam-nq-nuisance-weight-dose-engineering-v1"
EVALUATION = "kam-nq-nuisance-weight-dose-evaluation-v1"
TAPE_STUDY = "kam-nq-nuisance-weight-dose-scores-private-v1"
SCORE_FILES = {"scoring_role.py", "score_weight_dose.py", "fixture_weight_dose_score.py", "EVALUATION_PROSPECT.md"}
DEPENDENCIES = (
    (archived_score, "0787c1e080aaf2a8fb0c90ea46544fd1e1aee84bd3b38661a7ef6046cad34eb4"),
    (development_seal, "deab301066aa9e27c436f103eadb73ec2f145e35db0029d8479679fa100ef04c"),
    (native_learning, "48317317c0a4710ca8859982f4d4dda30e9aff5f928fec9118dcd538441b4ce7"),
    (native_objective, "f0b1ffabd49104bc60d0a06240cad2378eb618245742960ae68ebea7684bc872"),
    (native_stage, "6150342f3fea8ad1f91197decf690d63098aeccb2e4149434ddea062a4cc1f0e"),
    (commission_training_roles, "1fe932494b5540eac0cad7840f50419c3b4d4a02bbbdfc8dffe98438e1a38cff"),
)
require = custody.require


def slot(seed, route):
    return f"{seed}-{route}"


class SealedUp(nn.Module):
    """The represented effective map only. Route arithmetic remains in its native adapter."""

    def __init__(self, words, device):
        super().__init__()
        require(words.dtype == torch.bfloat16 and words.ndim == 2 and not words.requires_grad and
                bool(torch.isfinite(words).all()), "the effective write requires finite frozen BF16 words")
        self.register_buffer("weight", words.to(device=device, copy=True).contiguous())
        require(native_stage.same_words(self.weight.cpu(), words), "device staging changed exact up-map words")

    def forward(self, features):
        return F.linear(features, self.weight)


@contextmanager
def freeze_route(archived, route, device):
    require(route in ROUTES and not archived.training and not archived.cache_enabled
            and archived.cache is None and archived.mask is None
            and isinstance(archived.up, nn.Linear) and archived.up.bias is None,
            "the archived non-cache live route and one unmixed native up map are required")
    adapter = deepcopy(archived).to(device=device).requires_grad_(False).eval()
    adapter.sparse.fill_(True)
    adapter.silu.fill_(route == "top4-silu")
    require(bool(adapter.sparse) and bool(adapter.silu) == (route == "top4-silu"),
            "the fixed top-four query recipe did not install")
    handle = None if route == "top4-silu" else adapter.query_in.register_forward_hook(half_branch)
    try:
        yield adapter
    finally:
        if handle is not None:
            handle.remove()


def module_without_up(adapter):
    return {key: value for key, value in native_stage.module_version(adapter).items() if not key.startswith("up.")}


def score_with_up(score, routed, up, prompt, target, *, capture=False):
    observed = []

    def observe(module, _inputs, output):
        require(module is up and routed.up is up and not observed and isinstance(output, torch.Tensor)
                and output.shape == (1, prompt.numel()+target.numel()-1, up.weight.shape[0])
                and output.dtype == torch.bfloat16 and bool(torch.isfinite(output).all()),
                "the single native physical up injection did not observe its exact finite word layout")
        observed.append(output.detach().clone() if capture else True)

    original = routed.up
    routed.up = up
    hook = up.register_forward_hook(observe)
    try:
        values = score(prompt, target, routed)
    finally:
        hook.remove()
        routed.up = original
    require(len(observed) == 1 and routed.mask is None and routed.cache is None and not routed.cache_enabled
            and values.dtype == torch.bfloat16 and values.ndim == 2 and values.shape[0] == target.numel()
            and not values.requires_grad and bool(torch.isfinite(values).all()),
            "the exact B1 target rows or one native write call did not replay")
    return values, (observed[0] if capture else None)


def forward_kl(stock, edited):
    """KL(stock || edit), with an FP64 complement formula near equality."""
    require(stock.shape == edited.shape and stock.ndim == 2 and stock.dtype == edited.dtype == torch.bfloat16
            and stock.device == edited.device and len(stock) > 0, "exact BF16 teacher and student rows required")
    log_p, log_q = (F.log_softmax(value.double(), dim=-1) for value in (stock, edited))
    delta = log_q - log_p
    p = log_p.exp()
    near = delta.abs() <= 0.5
    nearby = torch.where(near, delta, 0.)
    # p(exp(delta)-1-delta) sums to KL. The split avoids exp overflow for large log-ratios.
    term = torch.where(near, p * (nearby.expm1() - nearby), log_q.exp() - p * (1. + delta))
    value = float(term.sum(dim=-1).mean())
    require(math.isfinite(value) and value >= 0., "nonfinite or negative represented predictive KL")
    return value


def tensors(row, device):
    prompts = {view: torch.tensor(row["views"][view], device=device, dtype=torch.long) for view in custody.VIEWS}
    target = torch.tensor(row["target"], device=device, dtype=torch.long)
    return prompts, target


def bound_issued(physics, stock, issued, seed, route):
    key = slot(seed, route)
    audit = physics["exact_attempt_diagnostics"]["0.05"]["passed_conditions"][key]
    require(native_stage.tensor_fingerprint(stock) == physics["six_conditions"][key]["stock_weight_sha256"]
            and custody.exact(issued, EDITS) and custody.exact(audit["by_signed_ray"], EDITS)
            and audit["target_frobenius"] == 0.05, "sealed physical words do not bind the reloaded archived stock")
    base = stock.double()
    by_name = {}
    for name in EDITS:
        candidate = issued[name]
        registered = audit["by_signed_ray"][name]
        require(type(candidate) is torch.Tensor and candidate.shape == stock.shape and candidate.dtype == torch.bfloat16
                and candidate.device.type == "cpu" and bool(torch.isfinite(candidate).all()),
                "one of the six exact issued BF16 weight matrices has an invalid layout")
        represented = float(torch.linalg.vector_norm(candidate.double()-base))
        changed = int((candidate.contiguous().view(torch.int16) != stock.contiguous().view(torch.int16)).sum())
        require(abs(represented-0.05) <= 0.05*0.05 and abs(represented-registered["frobenius"]) <= 1e-12
                and changed == registered["changed_bf16_words"] > 0,
                "an issued weight's measured physical dose or exact changed-word count differs")
        by_name[name] = (represented, native_stage.tensor_fingerprint(candidate))
    require(len({item[1] for item in by_name.values()}) == len(EDITS)
            and max(item[0] for item in by_name.values()) - min(item[0] for item in by_name.values()) <= 0.05*0.05,
            "physical matrix roles collapsed or escaped the frozen common dose")
    return {name: {"frobenius": item[0], "weight_sha256": item[1]} for name, item in by_name.items()}


def load_physics(args):
    safe = custody.read_json(args.physics, custody.PHYSICS)
    key_names = [slot(seed, route) for seed, route in SLOTS]
    require(safe["study"] == PHYSICS_STUDY and safe["job_id"] == "54273233"
            and safe["physics_protocol_sha256"] == PHYSICS_PROTOCOL and safe["selected_frobenius_radius"] == 0.05
            and safe["physics_admitted"] is True and safe["private_issued_weight_sha256"] == WEIGHT_TAPE
            and safe["score_or_prompt_opened"] is safe["model_forward_run"] is safe["independent_holdout_opened"] is False
            and custody.exact(safe["six_conditions"], key_names)
            and custody.exact(safe["exact_attempt_diagnostics"], {"0.05"})
            and safe["exact_attempt_diagnostics"]["0.05"]["failed_conditions"] == {}
            and custody.exact(safe["exact_attempt_diagnostics"]["0.05"]["passed_conditions"], key_names),
            "the complete source-blind common-dose physics must precede any input")
    raw = custody.read_sealed(args.weights, WEIGHT_TAPE, limit=32 * 1024**2)
    matrices = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    require(custody.exact(matrices, key_names) and all(custody.exact(value, EDITS) for value in matrices.values()),
            "the protected issued tape does not contain all six directions across the exact condition roster")
    return safe, matrices[slot(args.seed, args.route)]


@torch.no_grad()
def evaluate(role, rows, archived, issued, model, read, route, *, device):
    frozen = native_stage.module_version(model)
    archive_words = native_stage.tensor_state(archived)
    stock_word = archived.up.weight.detach().cpu().bfloat16().contiguous()
    replayed_views, native_forwards, edit_views, untouched_views = 0, 0, 0, 0
    commitments, records = sha256(), []
    ordered = sorted(rows, key=lambda row: (row["prompt_width"], row["id"]))
    canary_ids = {ordered[0]["id"], ordered[-1]["id"]}
    require(len(canary_ids) == 2 and len(rows) == 2*custody.ROLES[role], "wrong complete native work budget")
    with freeze_route(archived, route, device) as routed:
        original = routed.up
        constant = module_without_up(routed)
        stock = SealedUp(stock_word, device)
        alternatives = {name: SealedUp(issued[name], device) for name in EDITS}
        expected_layers = {name: native_stage.module_version(value) for name, value in alternatives.items()}
        frozen_stock = native_stage.module_version(stock)
        for row in rows:
            prompts, target = tensors(row, device)
            replay = role == "engineering" or row["id"] in canary_ids
            result = {"id": row["id"], "width_band": row["width_band"],
                      "stock": [], "untouched": [], "edits": {name: {"nll": [], "removed_kl": None} for name in EDITS}}
            for view in custody.VIEWS:
                prompt = prompts[view]
                base, physical = score_with_up(read, routed, stock, prompt, target, capture=replay)
                native_forwards += 1
                if replay:
                    reference, reference_physical = score_with_up(read, routed, original, prompt, target, capture=True)
                    require(native_stage.same_words(physical, reference_physical) and native_stage.same_words(base, reference),
                            "the explicit frozen BF16 stock replacement changed native write or answer-vocabulary words")
                    commitments.update(bytes.fromhex(native_stage.tensor_fingerprint(base)))
                    replayed_views += 1
                    native_forwards += 1
                    del physical, reference_physical, reference
                if role == "evaluation":
                    unchanged = read(prompt, target)
                    require(unchanged.shape == base.shape and unchanged.dtype == base.dtype
                            and bool(torch.isfinite(unchanged).all()), "untouched reader changed native target geometry")
                    result["stock"].append(float(archived_score.mean_token_nll(base, target)))
                    result["untouched"].append(float(archived_score.mean_token_nll(unchanged, target)))
                    untouched_views += 1
                    native_forwards += 1
                    del unchanged
                for name, up in alternatives.items():
                    output, _ = score_with_up(read, routed, up, prompt, target)
                    require(output.shape == base.shape, "a signed weight shifted exact supplied-answer rows")
                    edit_views += 1
                    native_forwards += 1
                    if role == "evaluation":
                        result["edits"][name]["nll"].append(float(archived_score.mean_token_nll(output, target)))
                        if view == "R":
                            result["edits"][name]["removed_kl"] = forward_kl(base, output)
                    del output
                del base
            require(module_without_up(routed) == constant and routed.up is original
                    and native_stage.module_version(stock) == frozen_stock
                    and all(native_stage.module_version(value) == expected_layers[name] for name, value in alternatives.items()),
                    "a frozen routed operand or one sealed weight buffer was modified")
            if role == "evaluation":
                scalars = (*result["stock"], *result["untouched"],
                           *(value for item in result["edits"].values() for value in (*item["nll"], item["removed_kl"])))
                require(all(math.isfinite(value) and value >= 0. for value in scalars), "invalid score-only aggregate record")
                records.append(result)
        require(native_stage.module_version(model) == frozen and native_stage.tensor_state(archived) == archive_words,
                "the archived model or live adapter versions changed")
    technical = {"stock_parity_views": replayed_views, "issued_weight_views": edit_views,
                 "untouched_views": untouched_views, "native_b1_count": native_forwards,
                 "stock_vocab_words_aggregate_sha256": commitments.hexdigest(),
                 "canary_prompt_widths": [ordered[0]["prompt_width"], ordered[-1]["prompt_width"]],
                 "stock_up_output_and_vocab_exact": True, "frozen_model_and_routed_operands_exact": True}
    expected = (24, 144, 0, 192) if role == "engineering" else (6, 432, 72, 582)
    require((replayed_views, edit_views, untouched_views, native_forwards) == expected and
            len(records) == (0 if role == "engineering" else 24), "the exact registered native work budget changed")
    return technical, records


def verify_stage(args):
    stage = args.stage_manifest.parent.resolve()
    custody.private_directory(stage)
    require(Path(__file__).resolve().parent == Path(custody.__file__).resolve().parent == stage
            and args.protocol.resolve() == stage/"EVALUATION_PROSPECT.md" and custody.pin(args.stage_sha256),
            "the exact source and evaluation prospect must share one owner stage")
    manifest = native_stage.pinned(args.stage_manifest, args.stage_sha256).decode("ascii")
    members = [line.split("  ") for line in manifest.splitlines()]
    named = {name: digest for digest, name in members}
    require(len(named) == len(members) and named.keys() == SCORE_FILES
            and named["EVALUATION_PROSPECT.md"] == custody.PROTOCOL and all(custody.pin(value) for value in named.values()),
            "the exact protected score logic and fixture manifest changed")
    for name, expected in named.items():
        path = stage/name
        require(not path.is_symlink(), "stage members require exact regular bytes")
        native_stage.pinned(path, expected)
    for module, expected in DEPENDENCIES:
        native_stage.pinned(Path(module.__file__), expected)
    native_stage.verify_imports()
    return stage


def load_role(args, stage):
    scope = stage/f"{args.role}-worker"
    custody.private_directory(scope)
    need = {"source-release.safe.json", "materialization.safe.json", "targets.private.json",
            "tokens.private.json", "ranges.private.json"}
    require({path.name for path in scope.iterdir()} == need, "score stage contains anything beyond its cleared role packet")
    material = custody.read_json(scope/"materialization.safe.json", args.materialization_sha256)
    release = custody.read_json(scope/"source-release.safe.json", args.release_sha256, limit=128*1024)
    custody.admit_release(release, args.role, material, args.materialization_sha256)
    if args.role == "engineering":
        require(args.engineering_root is None, "engineering cannot have another role or result path")
        previous = []
    else:
        require(args.engineering_root is not None and not args.engineering_root.resolve().is_relative_to(scope)
                and release["engineering_registry"]["engineering_materialization_sha256"] != args.materialization_sha256,
                "evaluation must be independent of the eight engineering articles")
        previous = custody.admit_engineering(release["engineering_registry"], args.stage_sha256, args.engineering_root)
    wire, ranges, targets = (custody.read_json(scope/name, release[field]) for name, field in (
        ("tokens.private.json", "wire_sha256"), ("ranges.private.json", "ranges_sha256"),
        ("targets.private.json", "target_packet_sha256")))
    return custody.assemble_role(material, args.materialization_sha256, wire, ranges, targets), release, previous


def publish(directory, meta, records):
    require(not os.path.lexists(directory), "score output must be fresh")
    with TemporaryDirectory(prefix=".nq-weight-dose-score-", dir=directory.parent) as working:
        pending = Path(working)/"sealed"
        pending.mkdir(mode=0o700)
        if records:
            tape = custody.write_once(pending/"scores.private.json", meta | {"study": TAPE_STUDY, "records": records})
            meta = meta | {"tape_sha256": tape}
        pin = custody.write_once(pending/"execution.safe.json", meta)
        require(not os.path.lexists(directory), "score output was already created")
        os.rename(pending, directory)
    return pin


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    job, account = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_JOB_ACCOUNT", "")
    require(custody.JOB.fullmatch(job) and account in ACCOUNTS
            and os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000", "the exact non-Bala native allocation is required")
    stage = verify_stage(args)
    native = native_stage.native_helper(args.native_helper)
    result_root = stage/"results"
    custody.private_directory(result_root)
    output = result_root/f"{args.role}-{slot(args.seed, args.route)}-{job}"
    require(not os.path.lexists(output), "native output is already present")
    physics, issued = load_physics(args)
    rows, release, prior = load_role(args, stage)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "the archived BF16 RTX runtime changed")
    model = native.load_reader(native.admit_model(args.model_root))
    device = next(model.parameters()).device
    adapter, checkpoint = archived_score.load_parent(args, native)
    stock = adapter.up.weight.detach().cpu().bfloat16().contiguous()
    dose = bound_issued(physics, stock, issued, args.seed, args.route)
    score = archived_score.scoring_function(model, model.model.layers[native_stage.BLOCK-1],
                                           lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        checked, records = evaluate(args.role, rows, adapter, issued, model, score, args.route, device=device)
    require(native.native_precision(torch) == native.REFERENCE_PRECISION, "native reader precision changed during the job")
    metadata = {"study": ENGINEERING if args.role == "engineering" else EVALUATION, "phase": args.role,
                "seed": args.seed, "route": args.route, "job_id": job, "account": account,
                "protocol_sha256": custody.PROTOCOL, "stage_sha256": args.stage_sha256, "physics_receipt_sha256": custody.PHYSICS,
                "weight_tape_sha256": WEIGHT_TAPE, "materialization_sha256": args.materialization_sha256,
                "wire_sha256": release["wire_sha256"], "ranges_sha256": release["ranges_sha256"],
                "owner_orientation_sha256": release["owner_orientation_sha256"], "target_packet_sha256": release["target_packet_sha256"],
                "source_release_sha256": args.release_sha256, "engineering_receipt_sha256": prior,
                "old_checkpoint_sha256": checkpoint, "stock_weight_sha256": native_stage.tensor_fingerprint(stock),
                "articles": len(rows), "articles_by_width": dict.fromkeys(custody.BANDS, custody.ROLES[args.role]),
                "views": list(custody.VIEWS), "edits": list(EDITS), "native_precision": native.REFERENCE_PRECISION,
                "archived_weight_selected_radius": 0.05, "physical_replay": dose, "technical": checked,
                "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
                "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN,
                "owner_orientation_opened": False, "independent_holdout_opened": False,
                "individual_scores_exported": False, "scores_serialized": bool(records)}
    return publish(output, metadata, records)


def main():
    p = ArgumentParser(__doc__)
    p.add_argument("--role", choices=tuple(custody.ROLES), required=True)
    p.add_argument("--seed", choices=SEEDS, type=int, required=True)
    p.add_argument("--route", choices=ROUTES, required=True)
    for name in ("protocol", "stage-manifest", "physics", "weights", "native-helper", "model-root", "fit-work", "fit-authority"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--engineering-root", type=Path)
    for name in ("stage-sha256", "materialization-sha256", "release-sha256"):
        p.add_argument(f"--{name}", required=True)
    os.umask(0o077)
    try:
        pin = run(p.parse_args())
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, subprocess.CalledProcessError) as problem:
        raise SystemExit(f"Native NQ weight-dose scoring stopped ({type(problem).__name__}).") from None
    print(pin, "execution.safe.json")


if __name__ == "__main__":
    main()
