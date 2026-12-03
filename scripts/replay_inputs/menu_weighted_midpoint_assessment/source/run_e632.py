"""Keyless E631 physical crossover with the pinned one-device E623 numerical runtime."""

import argparse
from contextlib import nullcontext
import gc
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from time import monotonic

import numpy as np
import represented_e632 as edit


HERE = Path(__file__).resolve().parent
STUDY = "kam-e632-menu-position-crossover-v1"
PROTOCOL = "18113aeec10ac70f2c6b90cd8cd3984cf1e886daeb3eeea9beb4ac704b91a53e"
REGISTRATION = "119559671fbdc27e49ee80a7136a7814ad82efe902cef1de2b3c247aa72d26ee"
SOURCE = "76d79d1ae659d4ac1e3b8817c25b47fe536efcda3350620a6113a6c17abd6cef"
E623_GRADE = "18e91c7162d556434b010439afaa4eb7e0972d6c449a1fddc7986d790427411d"
RUNTIME = {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "torch": "2.8.0+cu128",
           "transformers": "5.14.0", "tokenizers": "0.22.2"}
MODEL = ("meta-llama/Meta-Llama-3-8B-Instruct", "uf-hpg-2024-04-19")
BACKEND = "forced-SDPA-MATH-BF16-paired-4D"
NUMERIC = {"e568_stage_sha256": "33e4b999ec0f402f25a1815dea5a8b3307a653cd4409e92b60f5a6a64edaeef2",
           "e568_runtime_source_sha256": "96c9c6f9a486c6269c1dcf3d0b1529c69c81f91d8dd2f92d28ec22742126a64d",
           "e500_stage_sha256": "271498492dd58219f7c88e16a79b9e62ad41c2c3863b37c97d8be7cdcb98c2c9",
           "app_max_seconds": 1800, "max_cuda_reserved_bytes": 96 * 1024**3}
TECH_FAMILIES = 8
AXES = {"layout": list(edit.LAYOUTS), "mirror": list(edit.MIRRORS), "query": list(edit.QUERIES),
        "world": list(edit.WORLDS), "candidate": ["smaller_token_id", "larger_token_id"]}
TIMING_FIELDS = {"model_load_and_fixed_setup_s", "commissioning_capture_s", "technical_replay_s",
                 "worst_edited_score_b8_s", "worst_compact_reduce_b8_s"}
CANARY_NAMES = ("stock_2d_vs_4d_rows", "stock_repeat_rows", "physical_repeat_rows", "capture_returning_none_rows",
                "same_world_early_rows", "same_world_late_rows", "pristine_reload_rows", "edited_timing_probe_rows")
need = edit.need


def pin(value):
    return type(value) is str and edit.HEX.fullmatch(value) is not None


def wire(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def read(path, digest, limit, private=False):
    need(pin(digest) and path.is_absolute() and path.parent.resolve(strict=True) == path.parent,
         "canonical-bounded-pinned-input")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
        info = os.fstat(file.fileno())
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit and
             (not private or stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid()),
             "bounded-private-file")
        raw = file.read(limit + 1)
    need(len(raw) == info.st_size and sha256(raw).hexdigest() == digest, "exact-pinned-file-bytes")
    return raw


def write(path, raw):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "wb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    return sha256(raw).hexdigest()


def manifest(root, name, digest, *, nested=False):
    seen = {}
    for line in read(root / name, digest, 24_576).decode("ascii").splitlines():
        stamp, relative = line.split("  ", 1)
        path = Path(relative)
        need(not path.is_absolute() and relative == path.as_posix() and relative not in seen
             and ".." not in path.parts and (nested or len(path.parts) == 1), "closed-source-member-name")
        read(root / path, stamp, 1_048_576)
        seen[relative] = stamp
    return seen


def runtime_source(source):
    names = manifest(source, "E568_STAGE.sha256", NUMERIC["e568_stage_sha256"])
    rule = NUMERIC["e568_runtime_source_sha256"]
    file = source / "canary_e568.py"
    need(names.get(file.name) == rule, "exact-pinned-e568-runtime-member")
    spec = spec_from_file_location("e632_pinned_e568", file)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(source))
    exec(compile(read(file, rule, 131_072), str(file), "exec"), module.__dict__)
    return module


def role_arms(role):
    need(role in edit.ROLES, "registered-physical-role")
    return edit.ARMS[:1] if role == "commissioning" else edit.ARMS


def call_plan(role):
    families = edit.ROLES[role]
    capture, technical, score = 2 * families, 128, 2 * families * len(role_arms(role))
    return {"capture_b8": capture, "technical_b8": technical, "score_b8": score,
            "total_planned_b8": capture + technical + score, "hard_cap_b8": 384 if families == 64 else 2304}


def projected_seconds(timing):
    need(type(timing) is dict and set(timing) == TIMING_FIELDS and all(type(x) is float and math.isfinite(x) and x > 0.0
         for x in timing.values()), "finite-positive-full-shape-engineering-clocks")
    return 1.25 * (timing["model_load_and_fixed_setup_s"] + 2 * timing["commissioning_capture_s"]
                   + timing["technical_replay_s"] + 1792 * (timing["worst_edited_score_b8_s"] + timing["worst_compact_reduce_b8_s"]))


class Calls:
    def __init__(self, role):
        self.plan = call_plan(role)
        self.counts = {field: 0 for field in ("capture_b8", "technical_b8", "score_b8")}

    def take(self, category):
        key = category + "_b8"
        need(key in self.counts, "registered-runtime-call-kind")
        self.counts[key] += 1
        need(self.counts[key] <= self.plan[key] and self.total() <= self.plan["hard_cap_b8"], "forward-budget-before-call")

    def total(self):
        return sum(self.counts.values())

    def verify(self, before_scoring=False):
        expected = {key: (0 if before_scoring and key == "score_b8" else self.plan[key]) for key in self.counts}
        need(self.counts == expected and self.total() == sum(expected.values()), "exact-complete-physical-call-plan")


def numeric_rows(rows, role, card):
    families = edit.ROLES[role]
    need(type(rows) is list and len(rows) == families * 16, "complete-sealed-numeric-source-roster")
    handles = []
    tokens = np.empty((families, 2, 2, 2, 2, edit.WIDTH), dtype="<i8")
    observed = set()
    join = 0
    for ordinal in range(families):
        family = rows[join].get("family")
        need(pin(family), "exact-opaque-family-draw-key")
        handles.append(family)
        for il, layout in enumerate(edit.LAYOUTS):
            for im, mirror in enumerate(edit.MIRRORS):
                for iq, query in enumerate(edit.QUERIES):
                    for world in edit.WORLDS:
                        row = rows[join]
                        join += 1
                        identity = dict(family=family, layout=layout, mirror=mirror, query=query, world=world)
                        need(type(row) is dict and set(row) == {*identity, "tokens"}
                             and all(type(row[k]) is type(v) and row[k] == v for k, v in identity.items()), "exact-lossless-b8-axis-order")
                        ids = row["tokens"]
                        need(type(ids) is list and len(ids) == edit.WIDTH and ids[0] == 128000 and ids.count(128000) == 1
                             and all(type(t) is int and 0 <= t < edit.VOCAB for t in ids), "exact-complete-token-only-row")
                        immutable = tuple(ids)
                        need(immutable not in observed, "no-duplicate-physical-fixture-token-row")
                        observed.add(immutable)
                        tokens[ordinal, il, im, iq, world] = ids
    need(len(set(handles)) == families and sha256("".join(s + "\n" for s in handles).encode("ascii")).hexdigest() == card["family_roster_sha256"],
         "exact-roster-order-commitment")
    flat = np.ascontiguousarray(tokens.reshape(families, 2, 8, edit.WIDTH))
    menus = np.empty((families, 2, 8, 2), dtype="<i8")
    for layout, name in enumerate(edit.LAYOUTS):
        menus[:, layout] = np.sort(np.take(flat[:, layout], edit.MENUS[name], axis=-1), axis=-1)
    need(np.all(menus[..., 0] < menus[..., 1]) and np.all(menus == menus[:, :1, :1]) and
         np.array_equal(menus, np.sort(np.take(flat, (13, 24), axis=-1), axis=-1)), "identical-sorted-two-menu-ids-in-every-view")
    need(len(observed) == 16 * families, "complete-distinct-protected-token-roster")
    return flat, menus, tuple(handles)


def no_hooks(model):
    need(not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules()), "pristine-unhooked-stock-model")


class Physical:
    def __init__(self, torch, model, tokens, menus, families, role, calls, bound):
        self.t, self.model, self.tokens, self.menus, self.calls, self.bound = torch, model, tokens, menus, calls, bound
        self.families, self.role = families, role
        self.ops = edit.TorchBits(torch)
        self.positions = torch.arange(edit.WIDTH, dtype=torch.long, device="cuda").expand(edit.BATCH, -1).contiguous()
        self.stock = torch.ones((edit.BATCH, edit.WIDTH), dtype=torch.long, device="cuda")
        self.physical = self.ops.from_bits(edit.causal_mask())
        need(tuple(self.physical.shape) == (edit.BATCH, 1, edit.WIDTH, edit.WIDTH)
             and sha256(self.ops.to_bits(self.physical).tobytes()).hexdigest() == edit.MASK_SHA256,
             "actual-bf16-identical-causal-mask-bits")

    def __call__(self, family, layout, category, *, stock=False, observe=False, prepared=None, position=None, action=None, readout=True):
        self.bound()
        self.calls.take(category)
        need(type(family) is int and 0 <= family < self.tokens.shape[0] and type(layout) is int and 0 <= layout < 2
             and (not stock or (prepared is None and not observe)), "registered-b8-forward-geometry")
        no_hooks(self.model)
        if observe:
            need(prepared is position is action is None, "returning-none-capture-only")
            hook = edit.BandTap(self.model, self.ops)
        elif prepared is not None:
            need(type(prepared) is edit.Prepared and prepared.family == self.families[family] and prepared.role == self.role
                 and position in edit.BANDS and action in (*edit.TREATMENTS, "same-world"),
                 "pre-admitted-opposite-world-or-no-op-write")
            expected, issued = prepared.operands(layout, position, action)
            hook = edit.BandTap(self.model, self.ops, position, self.ops.from_bits(expected), self.ops.from_bits(issued))
        else:
            need(position is action is None, "pristine-stock-forward")
            hook = nullcontext()
        t = self.t
        payload = t.as_tensor(self.tokens[family, layout].copy(), dtype=t.long, device="cuda")
        need(tuple(payload.shape) == (edit.BATCH, edit.WIDTH), "fixed-b8-all-original-positions")
        with hook as tap:
            result = self.model.model(input_ids=payload, attention_mask=self.stock if stock else self.physical,
                                      position_ids=self.positions, use_cache=False)
        no_hooks(self.model)
        hidden = result.last_hidden_state
        need(self.ops.valid(hidden, edit.FULL_SHAPE), "finite-bf16-stock-output-hidden")
        full = None
        if readout:
            full = self.model.lm_head(hidden[:, edit.READOUT, :].contiguous())
            need(self.ops.valid(full, (edit.BATCH, edit.VOCAB)), "finite-original-full-vocabulary-logits")
        captured = self.ops.to_bits(tap.captured) if observe else None
        return full, captured

    def words(self, full):
        return self.ops.to_bits(full)

    def compact(self, full, family, layout):
        t = self.t
        ids = t.as_tensor(self.menus[family, layout].copy(), dtype=t.long, device="cuda")
        result = t.gather(full, 1, ids).float().contiguous().cpu().numpy()
        need(result.dtype == np.dtype("<f4") and result.shape == (8, 2) and np.all(np.isfinite(result))
             and not bool((result.view("<u4") & 0xffff).any()), "exact-two-bf16-menu-words-expanded-to-fp32")
        return result


def first_parity(driver, synchronize, tally):
    started = monotonic()
    anchors = {}
    for family in range(TECH_FAMILIES):
        for layout in range(2):
            stock = driver.words(driver(family, layout, "technical", stock=True)[0])
            stock_repeat = driver.words(driver(family, layout, "technical", stock=True)[0])
            bare = driver.words(driver(family, layout, "technical")[0])
            bare_repeat = driver.words(driver(family, layout, "technical")[0])
            for key, left, right in (("stock_repeat_rows", stock, stock_repeat), ("physical_repeat_rows", bare, bare_repeat),
                                     ("stock_2d_vs_4d_rows", stock, bare)):
                need(np.array_equal(left, right), "full-vocab-bit-parity-" + key.replace("_", "-"))
                tally[key] += edit.BATCH
            anchors[family, layout] = bare
    synchronize()
    return anchors, monotonic() - started


def captured_role(driver, handles, role, anchors, synchronize, tally):
    prepared, worst_capture_and_prepare, noop_seconds = [], 0.0, 0.0
    dose = edit.DoseSummary()
    for family, handle in enumerate(handles):
        begun = monotonic()
        rectangle = np.empty((2, *edit.FULL_SHAPE), dtype="<u2")
        for layout in range(2):
            full, words = driver(family, layout, "capture", observe=True, readout=family < TECH_FAMILIES)
            need(type(words) is np.ndarray and words.shape == edit.FULL_SHAPE and edit.finite_bf16(words),
                 "full-uncached-finite-68-row-donor-capture")
            if family < TECH_FAMILIES:
                need(np.array_equal(anchors[family, layout], driver.words(full)), "returning-none-full-vocab-parity")
                tally["capture_returning_none_rows"] += edit.BATCH
            rectangle[layout] = words
        current = edit.prepare(role, handle, rectangle, dose)
        prepared.append(current)
        synchronize()
        driver.bound()
        worst_capture_and_prepare = max(worst_capture_and_prepare, monotonic() - begun)
        if family < TECH_FAMILIES:
            begun = monotonic()
            for layout in range(2):
                for position in edit.POSITIONS:
                    unchanged = driver(family, layout, "technical", prepared=current, position=position, action="same-world")[0]
                    need(np.array_equal(anchors[family, layout], driver.words(unchanged)), "same-world-write-exact-full-logit-parity")
                    tally["same_world_" + position + "_rows"] += edit.BATCH
            synchronize()
            noop_seconds += monotonic() - begun
    return prepared, dose.seal(len(handles)), 64 * worst_capture_and_prepare, noop_seconds


def reload_and_numerical_probes(driver, prepared, anchors, synchronize, tally):
    t0 = monotonic()
    worst_edited, worst_reduce = 0.0, 0.0
    probes = set()
    for family in range(TECH_FAMILIES):
        for layout in range(2):
            again = driver(family, layout, "technical")[0]
            need(np.array_equal(anchors[family, layout], driver.words(again)), "pristine-reload-full-vocab-bit-parity")
            tally["pristine_reload_rows"] += edit.BATCH
            position, action = edit.ASSIGNMENTS[family % len(edit.ASSIGNMENTS)]
            probes.add((layout, position, action))
            synchronize()
            started = monotonic()
            edited, _ = driver(family, layout, "technical", prepared=prepared[family], position=position, action=action)
            synchronize()
            worst_edited = max(worst_edited, monotonic() - started)
            started = monotonic()
            driver.compact(edited, family, layout)
            synchronize()
            worst_reduce = max(worst_reduce, monotonic() - started)
            tally["edited_timing_probe_rows"] += edit.BATCH
    need(probes == {(layout, position, action) for layout in range(2) for position, action in edit.ASSIGNMENTS},
         "measured-full-shape-every-edited-arm-and-both-layouts")
    return monotonic() - t0, worst_edited, worst_reduce


def score(driver, role, prepared):
    arms = role_arms(role)
    families = edit.ROLES[role]
    output = np.empty((len(arms), families, 2, 2, 2, 2, 2), dtype="<f4")
    for arm in range(len(arms)):
        for family in range(families):
            for layout in range(2):
                kwargs = {}
                if arm:
                    position, action = edit.ASSIGNMENTS[arm - 1]
                    kwargs = {"prepared": prepared[family], "position": position, "action": action}
                full, _ = driver(family, layout, "score", **kwargs)
                output[arm, family, layout] = driver.compact(full, family, layout).reshape(2, 2, 2, 2)
    return output


def common_card(args, card, runtime, commission_pin):
    need(card["source_sha256"] == SOURCE and card["protocol_sha256"] == PROTOCOL and
         card["registration_sha256"] == REGISTRATION and card["e623_grade_sha256"] == E623_GRADE and
         card["commissioning_grade_sha256"] == commission_pin and card["role"] == args.role,
         "physical-worker-prior-identity-chain")
    return {"study": STUDY, "role": args.role, "stage_sha256": args.stage_sha256, "source_sha256": SOURCE,
            "e631_protocol_sha256": PROTOCOL, "e631_registration_sha256": REGISTRATION,
            "e623_safe_assessment_sha256": E623_GRADE, "commissioning_grade_sha256": commission_pin,
            "worker_sha256": args.worker_sha256, "prompt_sha256": card["prompt_sha256"],
            "family_roster_sha256": card["family_roster_sha256"], "families": edit.ROLES[args.role],
            "batch_size": edit.BATCH, "width": edit.WIDTH, "backend": BACKEND,
            "runtime": runtime, "model": list(MODEL), "keys_opened": False}


def technical_card(common, tally, dose, timing, cap, peak):
    role = common["role"]
    n = edit.ROLES[role]
    need(tally == dict.fromkeys(CANARY_NAMES, TECH_FAMILIES * 2 * edit.BATCH), "all-first-eight-full-logit-technical-comparisons")
    need(type(cap) is int and 0 < peak <= cap <= NUMERIC["max_cuda_reserved_bytes"], "actual-effective-reservation-cap-and-peak")
    return common | {"status": "technical-pass", "arms": list(role_arms(role)),
                     "geometry": edit.GEOMETRY, "full_logit_canaries": tally,
                     "cross_query_prefix_pairs": 8 * n, "cross_layout_prefix_pairs": 8 * n,
                     "all_host_issued_and_off_band_bits_checked": True, "layer": edit.LAYER,
                     "mask_sha256": edit.MASK_SHA256, "dose": dose, "call_plan": call_plan(role),
                     "timing": timing, "assessment_projected_seconds": projected_seconds(timing),
                     "effective_reserved_cap_bytes": cap, "technical_peak_reserved_bytes": peak, "tf32": False,
                     "full_vocab_or_hidden_archived": False}


def publish(args, common, tech_pin, values, calls, elapsed, peak):
    need(values.dtype == np.dtype("<f4") and values.shape == (len(role_arms(args.role)), edit.ROLES[args.role], 2, 2, 2, 2, 2)
         and bool(np.isfinite(values).all()) and not bool((values.view("<u4") & 0xffff).any()), "complete-fixed-menu-score-rectangle")
    archive = io.BytesIO()
    np.savez(archive, menu_logits=values)
    raw = archive.getvalue()
    need(0 < len(raw) <= 262_144 and type(elapsed) is float and math.isfinite(elapsed)
         and 0 < elapsed < NUMERIC["app_max_seconds"], "bounded-compact-egress-and-application-time")
    metadata = {"file": "compact.private.npz", "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                "arrays": {"menu_logits": {"dtype": values.dtype.str, "shape": list(values.shape)}}}
    receipt = common | {"status": "complete-keyless-compact-score", "technical_sha256": tech_pin,
                        "arms": list(role_arms(args.role)), "axes": AXES, "compact": metadata,
                        "candidate_column_order": "ascending-token-id", "score_calls": calls.counts["score_b8"],
                        "total_b8_calls": calls.total(), "elapsed_seconds": elapsed, "peak_reserved_bytes": peak,
                        "full_vocab_or_hidden_archived": False}
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".e632-seal-") as scratch:
        root = Path(scratch)
        need(write(root / "compact.private.npz", raw) == metadata["sha256"], "exact-complete-compact-escrow")
        stamp = write(root / "score.safe.json", wire(receipt))
        linked = False
        try:
            os.link(root / "compact.private.npz", args.output / "compact.private.npz", follow_symlinks=False)
            linked = True
            os.link(root / "score.safe.json", args.output / "score.safe.json", follow_symlinks=False)
        except OSError:
            if linked:
                (args.output / "compact.private.npz").unlink()
            raise
    return stamp


def physical_run(args, source, old, tokens, menus, handles, commission_pin, begun, progress):
    import torch

    require_env = (os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
                   and not os.environ.get("SLURM_ARRAY_TASK_ID"))
    need(require_env and torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0,
         "offline-exactly-one-registered-cuda-device")
    setup_t0 = monotonic()
    runtime, model_identity, load_model, cast = old.gpu_runtime(args, NUMERIC, torch)
    need(runtime == RUNTIME and model_identity == MODEL, "exact-inherited-runtime-and-stock-model-revision")
    torch.cuda.reset_peak_memory_stats()
    calls = Calls(args.role)
    tally = dict.fromkeys(CANARY_NAMES, 0)

    def bound():
        return old.bound(torch, begun, NUMERIC)

    def load():
        bound()
        model, tokenizer = load_model(args.model)
        del tokenizer
        old.assert_model(torch, model, torch.bfloat16)
        no_hooks(model)
        driver = Physical(torch, model, tokens, menus, handles, args.role, calls, bound)
        torch.cuda.synchronize()
        bound()
        return model, driver

    progress.update(phase="stock-physical-canaries-and-role-dose-admission", model_attempted=True)
    model, original = load()
    setup = monotonic() - setup_t0
    with old.forced_math(torch, cast):
        anchors, baseline_clock = first_parity(original, torch.cuda.synchronize, tally)
        prepared, dose, capture_clock, noop_clock = captured_role(original, handles, args.role, anchors, torch.cuda.synchronize, tally)
    no_hooks(model)
    del original, model
    load_t0 = monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    model, clean = load()
    setup += monotonic() - load_t0
    common = common_card(args, source, runtime, commission_pin)
    progress["phase"] = "pristine-reload-and-full-shape-budget"
    with old.forced_math(torch, cast):
        replay_clock, edited_clock, compact_clock = reload_and_numerical_probes(clean, prepared, anchors, torch.cuda.synchronize, tally)
        del anchors
        calls.verify(before_scoring=True)
        cap = bound()
        timing = {"model_load_and_fixed_setup_s": setup, "commissioning_capture_s": capture_clock,
                  "technical_replay_s": baseline_clock + noop_clock + replay_clock,
                  "worst_edited_score_b8_s": edited_clock, "worst_compact_reduce_b8_s": compact_clock}
        tech = technical_card(common, tally, dose, timing, cap, int(torch.cuda.max_memory_reserved()))
        tech_pin = write(args.output / "technical.safe.json", wire(tech))
        progress["technical_sha256"] = tech_pin
        need(args.role == "commissioning" or tech["assessment_projected_seconds"] < NUMERIC["app_max_seconds"],
             "assessment-live-engineering-projection-cap")
        progress["phase"] = "complete-compact-only-menu-scoring"
        values = score(clean, args.role, prepared)
    torch.cuda.synchronize()
    old.assert_model(torch, model, torch.bfloat16)
    no_hooks(model)
    bound()
    calls.verify()
    progress["phase"] = "sealed-compact-output"
    return publish(args, common, tech_pin, values, calls, monotonic() - begun, int(torch.cuda.max_memory_reserved()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", required=True, choices=edit.ROLES)
    for name in ("worker", "e568-source", "e500", "parent", "model", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("stage-sha256", "worker-sha256"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--commissioning-grade", type=Path)
    p.add_argument("--commissioning-grade-sha256")
    args = p.parse_args()
    begun = monotonic()
    need(args.output.is_absolute() and args.output.parent.resolve(strict=True) == args.output.parent,
         "fresh-canonical-role-output")
    args.output.mkdir(mode=0o700)
    progress = {"phase": "source-and-commissioning-custody", "model_attempted": False, "technical_sha256": None}
    try:
        names = manifest(HERE.parent, "E632_STAGE.sha256", args.stage_sha256, nested=True)
        need({"source/run_e632.py", "source/represented_e632.py", "source/fixture_physical_e632.py",
              "source/source_e632.py", "source/E632_SOURCE.sha256"} <= set(names)
             and names["source/E632_SOURCE.sha256"] == SOURCE, "complete-fixed-assembled-physical-stage")
        import source_e632 as source
        need(source.stage(SOURCE) == SOURCE and source.PROTOCOL == PROTOCOL and source.REGISTRATION == REGISTRATION
             and source.E623_GRADE == E623_GRADE, "exact-independent-source-authority")
        commission_pin = source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=SOURCE,
                                           commissioning_grade=args.commissioning_grade,
                                           commissioning_grade_sha256=args.commissioning_grade_sha256)
        card, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                        role=args.role, commissioning_grade_sha256=commission_pin)
        common_card(args, card, RUNTIME, commission_pin)
        tokens, menus, handles = numeric_rows(rows, args.role, card)
        old = runtime_source(args.e568_source)
        print(physical_run(args, card, old, tokens, menus, handles, commission_pin, begun, progress))
    except Exception as error:
        reason = str(error)
        write(args.output / "stopped.safe.json", wire({
            "study": STUDY, "role": args.role, "stage_sha256": args.stage_sha256, "status": "stopped",
            "keys_opened": False, "exception_type": type(error).__name__,
            "reason": reason if re.fullmatch(r"e(?:500|568|632)-[a-z0-9-]+", reason) else "runtime-or-input-exception",
            **progress,
        }))
        raise SystemExit("e632-stopped-see-count-only-receipt") from None


if __name__ == "__main__":
    main()
