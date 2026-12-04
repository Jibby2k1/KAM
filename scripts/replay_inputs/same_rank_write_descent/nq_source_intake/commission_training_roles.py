"""Commission paired basis construction and the matched native loss on generated roles."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import native_rank_commission as native_stage
from basis_construction import BasisAccumulator, BasisFamily, ConstructionStop
from native_objective import VIEWS, b1_target_logits, capture_write_derivative, coefficient_step, view_loss
from route_control import fixed_route_write


STUDY = "kam-same-rank-native-generated-roles-v1"
ROUTE = "top4-odd"
SHUFFLE_SEED, STRATUM = 914019, 64
BASIS_RANK_FLOOR, MARGINAL_GAP_FLOOR = 1e-7, 1e-6
GENERATED_VOCABULARY = 128000
require = native_stage.require


def generated_inputs(case, width, *, bos, device):
    generator = torch.Generator(device="cpu").manual_seed(914031 + case)
    prompt = torch.randint(0, GENERATED_VOCABULARY, (width,), generator=generator)
    prompt[0] = bos
    targets = torch.randint(0, GENERATED_VOCABULARY, (3,), generator=generator)
    intact, sham, removed = prompt.clone(), prompt.clone(), prompt.clone()
    sham[width // 3] = (sham[width // 3] + 1) % GENERATED_VOCABULARY
    removed[width // 2] = (removed[width // 2] + 1) % GENERATED_VOCABULARY
    return {name: values.to(device) for name, values in zip(VIEWS, (intact, sham, removed), strict=True)}, targets.to(device)


def scoring_function(model, block, mixed):
    def score(prompt, targets, adapter=None):
        if adapter is None:
            return b1_target_logits(model, prompt, targets, mixed_precision=mixed)
        with native_stage.attach(block, adapter):
            return b1_target_logits(model, prompt, targets, adapter=adapter, mixed_precision=mixed)
    return score


def collect(model, block, archived, parent, mixed, bos):
    roster = tuple(BasisFamily(sha256(f"generated roles {i}".encode("ascii")).hexdigest(), i // 8) for i in range(16))
    accumulator = BasisAccumulator(archived.up.weight.bfloat16().double(), roster, role="basis",
                                   shuffle_seed=SHUFFLE_SEED, stratum_width=STRATUM,
                                   min_relative_singular=BASIS_RANK_FLOOR, min_relative_eigengap=MARGINAL_GAP_FLOOR,
                                   moment_device="cuda")
    score = scoring_function(model, block, mixed)
    stock_replayed = False
    one_long_g_fragment = None
    with fixed_route_write(archived, parent, ROUTE) as adapter:
        adapter.to(device="cuda").requires_grad_(False)
        for index, family in enumerate(roster):
            views, targets = generated_inputs(index, 128 if index < 8 else 256, bos=bos, device="cuda")
            with torch.no_grad():
                teacher = score(views["R"], targets)
            if not stock_replayed:
                fitted_up, adapter.up = adapter.up, deepcopy(archived.up).to(device="cuda").requires_grad_(False)
                try:
                    with torch.no_grad():
                        reference = score(views["I"], targets, adapter)
                finally:
                    adapter.up = fitted_up
                with torch.no_grad():
                    candidate = score(views["I"], targets, adapter)
                    alternate = targets.clone()
                    alternate[1] = (alternate[1] + 1) % GENERATED_VOCABULARY
                    changed = score(views["I"], alternate, adapter)
                require(native_stage.same_words(reference, candidate)
                        and native_stage.same_words(candidate[:2], changed[:2]),
                        "multitoken stock replay or causal target-prefix control failed")
                stock_replayed = True
            for view in VIEWS:
                derivative = capture_write_derivative(
                    adapter.up, lambda: score(views[view], targets, adapter),
                    lambda logits: view_loss(view, logits, targets, teacher if view == "R" else None),
                )
                accumulator.add_prompt(family.id, view, derivative.positions, derivative.features, derivative.covectors)
        # Exercise the full 8K teacher-forced width without changing the generated basis roster.
        long_prompts, long_targets = generated_inputs(17, 8190, bos=bos, device="cuda")
        long = capture_write_derivative(adapter.up, lambda: score(long_prompts["I"], long_targets, adapter),
                                        lambda logits: view_loss("I", logits, long_targets))
        require(len(long.positions) == 8192, "generated multitoken 8K row count changed")
        one_long_g_fragment = int(torch.count_nonzero(long.covectors))
    require(stock_replayed and one_long_g_fragment > 0, "full-width multitoken covector is unresolved")
    return accumulator.finish(), one_long_g_fragment


def test_updates(model, block, archived, basis, mixed, bos):
    score = scoring_function(model, block, mixed)
    views, targets = generated_inputs(18, 128, bos=bos, device="cuda")
    with torch.no_grad():
        teacher = score(views["R"], targets)
    summaries = {}
    for name in ("parent", "paired", "marginal", "shuffled"):
        with fixed_route_write(archived, getattr(basis, name), ROUTE) as adapter:
            adapter.to(device="cuda")
            parameter = adapter.up.coefficient
            native_stage.check_frozen_parameters(model, adapter, parameter)
            frozen = native_stage.module_version(adapter, skip=parameter)
            with torch.no_grad():
                before = score(views["I"], targets, adapter)
                stock = native_stage.represented_words(adapter.up).clone()
            result = coefficient_step(adapter.up, lambda view: score(views[view], targets, adapter),
                                      targets, teacher, rate=0.03125, max_grad_norm=1.0)
            with torch.no_grad():
                after = score(views["I"], targets, adapter)
                changed_words = int(torch.count_nonzero(native_stage.represented_words(adapter.up) != stock))
            require(native_stage.module_version(adapter, skip=parameter) == frozen and changed_words > 0
                    and not native_stage.same_words(before, after), "a generated basis did not issue a changed native write")
            native_stage.check_frozen_parameters(model, adapter, parameter)
            summaries[name] = result | {"changed_bf16_weight_words": changed_words}
    return summaries


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("native-helper", "model-root", "fit-work", "fit-authority", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    native_stage.verify_imports()
    native = native_stage.native_helper(args.native_helper)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "expected pinned native RTX runtime")
    model = native.load_reader(native.admit_model(args.model_root))
    before = native_stage.module_version(model)
    archived, parent, identity = native_stage.load_archive(args.fit_work, args.fit_authority, args.model_root, native)
    block = model.model.layers[native_stage.BLOCK - 1]
    mixed = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        try:
            basis, wide_nonzero = collect(model, block, archived, parent, mixed, native.USER_HEADER[0])
        except ConstructionStop as exc:
            basis_summary, updates, wide_nonzero = exc.summary, {}, None
        else:
            basis_summary = basis.summary
            updates = test_updates(model, block, archived, basis, mixed, native.USER_HEADER[0])
    require(native_stage.module_version(model) == before, "untouched reader parameter versions changed")
    result = {"study": STUDY, "job_id": os.environ.get("SLURM_JOB_ID"), "generated_only": True,
              "real_data_opened": False, "route": ROUTE, "identity": identity,
              "original_reader_versions_unchanged": True, "basis": basis_summary, "steps": updates,
              "full_8192_multitoken_covector_nonzero_words": wide_nonzero,
              "native_precision": native.REFERENCE_PRECISION, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    print(native_stage.write_once(args.out, result), args.out.name)


if __name__ == "__main__":
    main()
