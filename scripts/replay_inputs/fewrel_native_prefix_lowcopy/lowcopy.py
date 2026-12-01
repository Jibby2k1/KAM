#!/usr/bin/env python3
"""Test exact one-shot broadcast and append with the frozen MLX reader."""

from argparse import ArgumentParser
import importlib.util
import inspect
import json
import os
from pathlib import Path
from statistics import median

import numpy as np


BASE = Path(__file__).resolve().parent
PARENT = BASE.parent / "native_prefix_reader"
EARLIER = BASE.parent / "native_prefix_timing_panel"
DEPS = Path("/private/tmp/kam-native-transfer-local-nov28/deps")
FIXTURE = BASE / "fixture.json"
FIXTURE_SEAL = BASE / "fixture-admission.json"
NATURAL = BASE / "natural.private.json"
NATURAL_RECEIPT = BASE / "natural-receipt.json"
FULL, ORIGINAL, LOW = "full-batch", "prefix-batch", "oneshot-prefix-batch"
ARMS = (FULL, ORIGINAL, LOW)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


support = load_module("frozen_warm_support", EARLIER / "panel.py")
digest, read, dump, require = support.digest, support.read, support.dump_new, support.require


def verify_source():
    plan = read(BASE / "protocol.json")
    lock = BASE / "execution-lock.json"
    for name, expected in read(lock)["files"].items():
        require(digest(BASE / name) == expected, "locked source changed")
    src = plan["source"]
    require(digest(BASE / "protocol.json") == read(BASE / "design-lock.json")["protocol_sha256"],
            "prospective protocol changed")
    require(digest(BASE / "ancestor-native.py") == src["reader_sha256"]
            and digest(BASE / "ancestor-protocol.json") == src["reader_protocol_sha256"], "ancestral code changed")
    require(digest(EARLIER / "execution-lock.json") == src["parent_warm_execution_lock_sha256"]
            and digest(EARLIER / "panel.py") == read(EARLIER / "execution-lock.json")["files"]["panel.py"],
            "antecedent sampler source changed")
    return plan, digest(lock)


def cache_type(mx, native):
    class OneShotCache(native):
        def __init__(self, k, v, prefix):
            super().__init__()
            require(prefix > 0 and k.shape[0] == v.shape[0] == 1
                    and k.shape[2] == v.shape[2] == prefix, "bad prefix shape")
            self.offset, self.prefix_k, self.prefix_v = prefix, k, v

        def update_and_fetch(self, keys, values):
            k, v = self.prefix_k, self.prefix_v
            require(k is not None and v is not None, "one-shot cache cannot be extended")
            require(0 < keys.shape[2] == values.shape[2] and keys.shape[0] == values.shape[0] == 4,
                    "bad suffix shape")
            require(keys.dtype == k.dtype and values.dtype == v.dtype
                    and keys.shape[1::2] == k.shape[1::2] and values.shape[1::2] == v.shape[1::2],
                    "prefix and suffix schemas disagree")
            self.keys = mx.concatenate((mx.broadcast_to(k, (4, *k.shape[1:])), keys), axis=2)
            self.values = mx.concatenate((mx.broadcast_to(v, (4, *v.shape[1:])), values), axis=2)
            self.offset += keys.shape[2]
            self.prefix_k = self.prefix_v = None
            return self.keys, self.values
    return OneShotCache


def make_reader(plan, path):
    src = plan["source"]
    require(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1", "offline environment required")
    for name, expected in src["installed_dependency_sha256"].items():
        require(digest(DEPS / name) == expected, "registered installed dependency changed")
    ancestor = load_module("frozen_prefix_reader", BASE / "ancestor-native.py")
    ancestor.PATH = BASE / "ancestor-protocol.json"

    class Reader(ancestor.Runner):
        def score(self, job, arm):
            if arm != LOW:
                return super().score(job, arm)
            width = ancestor.common_prefix(job)
            live = self.make_cache(self.model)
            require(all(type(cache) is self.kv_type for cache in live), "ancestral prefix cache type changed")
            self.model.model(self.matrix([job[0][:width]]), cache=live)
            branches = []
            for cache in live:
                k, v, offset = cache.state
                require(offset == width and len(job) == 4, "incompatible layer offset")
                branches.append(self.oneshot(k[..., :width, :], v[..., :width, :], width))
            return self.read([seq[width:] for seq in job], cache=branches)

    reader = Reader(path)
    from mlx_lm.models import base, llama
    for symbol, name in ((reader.kv_type, "mlx_lm/models/cache.py"), (llama.Attention, "mlx_lm/models/llama.py"),
                         (base.scaled_dot_product_attention, "mlx_lm/models/base.py")):
        require(Path(inspect.getfile(symbol)).resolve() == (DEPS / name).resolve(), "installed model symbol path differs")
    require(Path(reader.mx.__file__).resolve() == (DEPS / "mlx/core.cpython-311-darwin.so").resolve(),
            "installed binary path differs")
    require(all(reader.runtime[k] == v for k, v in src["framework_versions"].items()), "framework version changed")
    reader.oneshot = cache_type(reader.mx, reader.kv_type)
    return reader, ancestor


def cache_fixture(reader, config):
    mx = reader.mx
    rng = np.random.default_rng(config["raw_cache_seed"])

    def tensor(batch, tokens):
        values = rng.standard_normal((batch, 4, tokens, 16), dtype=np.float32)
        values.reshape(-1)[::61] = np.float32(-0.0)
        return mx.array(values).astype(mx.bfloat16)

    rows = []
    for p in config["prefix_lengths"]:
        for s in config["suffix_lengths"]:
            pk, pv, sk, sv = (tensor(n, t) for n, t in ((1, p), (1, p), (4, s), (4, s)))
            old = reader.kv_type()
            old.state = (mx.repeat(pk, 4, axis=0), mx.repeat(pv, 4, axis=0), p)
            new = reader.oneshot(pk, pv, p)
            expected, active = old.update_and_fetch(sk, sv), new.update_and_fetch(sk, sv)
            a, b = ([np.asarray(t.view(mx.uint16)) for t in sides] for sides in (expected, active))
            stopped = False
            try:
                new.update_and_fetch(sk, sv)
            except ValueError:
                stopped = True
            rows.append({
                "prefix": p, "suffix": s, "logical_BF16_elements": sum(t.size for t in a),
                "different_elements": sum(int(np.count_nonzero(x != y)) for x, y in zip(a, b, strict=True)),
                "offsets_exact": old.offset == new.offset == p + s,
                "active_storage_has_no_spare_capacity": new.keys.shape[2] == new.values.shape[2] == p + s,
                "second_update_rejected": stopped,
            })
    return rows


def compare(a, b):
    return {"bits_equal": int(np.count_nonzero(a.view(np.uint32) == b.view(np.uint32))),
            "decision_or_tie_changes": support.decisions(a, b)}


def compare_all(full, original, low):
    return {"original_vs_full": compare(full, original), "oneshot_vs_full": compare(full, low),
            "oneshot_vs_original": compare(original, low)}


def exact(readout):
    return (readout["oneshot_vs_original"]["bits_equal"] == 8
            and not any(row["decision_or_tie_changes"] for row in readout.values()))


def generated(reader, ancestor, config):
    views = [r | {"tokens": ["Mara", "was", "arranged", "by", "Tao", "."]} for r in ancestor.generated()]
    tokens = [r[0] for r in reader.encode(views, "anonymized")]
    prefix = ancestor.common_prefix(tokens)
    filler = reader.tokenizer.encode(" Wind moved lightly through the empty courtyard." * 200, add_special_tokens=False)
    require(prefix > 12 and len(filler) >= max(config["reader_prefix_additions"]), "bad generated seed fixture")
    result = []
    for extra in config["reader_prefix_additions"]:
        test = [row[:prefix-12] + filler[:extra] + row[prefix-12:] for row in tokens]
        require(ancestor.common_prefix(test) == prefix + extra, "matched generated token count drift")
        result.append(({"added_shared_prefix_tokens": extra}, test))
    return result


def fixture(model, plan, lock):
    reader, ancestor = make_reader(plan, model)
    cfg = plan["generated"]
    direct = cache_fixture(reader, cfg)
    rows = [note | {"readout": compare_all(*(reader.score(tokens, arm) for arm in ARMS))}
            for note, tokens in generated(reader, ancestor, cfg)]
    cache_ok = all(row["different_elements"] == 0 and row["offsets_exact"]
                   and row["active_storage_has_no_spare_capacity"] and row["second_update_rejected"] for row in direct)
    model_ok = all(exact(row["readout"]) for row in rows)
    dump(FIXTURE, {"execution_lock_sha256": lock, "runtime": reader.runtime, "raw_cache": direct,
                   "generated_readout": rows, "raw_cache_exact": cache_ok, "generated_readout_exact": model_ok,
                   "natural_admitted": cache_ok and model_ok, "timing_measurements": 0,
                   "natural_inputs_or_gold_files_opened": 0})
    dump(FIXTURE_SEAL, {"fixture_sha256": digest(FIXTURE), "execution_lock_sha256": lock,
                        "natural_admitted": cache_ok and model_ok})
    print(json.dumps({"cache_exact": cache_ok, "model_exact": model_ok, "natural_admitted": cache_ok and model_ok}))


def admission(lock):
    receipt = read(FIXTURE_SEAL)
    result = read(FIXTURE)
    require(digest(FIXTURE) == receipt["fixture_sha256"]
            and result["execution_lock_sha256"] == receipt["execution_lock_sha256"] == lock, "generated fixture receipts changed")
    require(result["natural_admitted"] and receipt["natural_admitted"], "generated exactness did not admit natural timing")
    return receipt


def select_natural(plan, lock):
    admit = admission(lock)
    source = plan["source"]
    root = PARENT / "native-v1"
    before = EARLIER / "panel.private.json"
    require(digest(root / "blind-case-pairs.json") == source["blind_source_sha256"]
            and digest(root / "input-lock.json") == source["blind_input_lock_sha256"]
            and digest(before) == source["parent_warm_panel_sha256"]
            and digest(before) == read(EARLIER / "execution-lock.json")["files"]["panel.private.json"],
            "locked blind or predecessor panel source changed")
    original = read(root / "blind-case-pairs.json")
    prior_ids = {original[f"{r['family']}-{r['variant']}"][r["pair_position"]]["pair"] for r in read(before)}
    require(len(prior_ids) == 12 and original["creation-anonymized"][0]["pair"] not in prior_ids,
            "predecessor scope changed")
    smaller = {name: [row for row in rows if row["pair"] not in prior_ids] for name, rows in original.items()}
    spec = plan["natural"]
    design = {"sample": {"families": spec["families"], "natural_quartets": 12, "per_family": spec["rows_per_family"],
                         "per_variant_in_each_family": 2, "hash_salt": spec["hash_salt"]}}
    coords, counts = support.build_panel(design, smaller)
    return smaller, coords, {
        "natural_quartets": len(coords), "natural_presentations": len(coords)*4,
        "family_variant_counts": counts, "previous_timing_pairs_excluded": 12, "prototype_pair_excluded": True,
        "old_score_or_gold_files_opened": 0, "generated_fixture_sha256": admit["fixture_sha256"],
    }


def timing(reader, tasks, blocks, seed):
    warm = [{arm: reader.score(job, arm) for arm in ARMS} for _, job in tasks]
    logs = [{arm: [] for arm in ARMS} for _ in tasks]
    paired = [[] for _ in tasks]
    rng = np.random.default_rng(seed)
    for _ in range(blocks):
        for i in rng.permutation(len(tasks)):
            measured = {}
            for arm in rng.permutation(ARMS):
                values, row = reader.timed(tasks[i][1], arm)
                measured[arm] = values
                logs[i][arm].append(row | {"same_arm_repeat": compare(warm[i][arm], values)})
            paired[i].append(compare_all(*(measured[arm] for arm in ARMS)))
    out = []
    for i, ((meta, tokens), entries) in enumerate(zip(tasks, logs, strict=True)):
        a, b = entries[LOW], entries[ORIGINAL]
        require(all(t["active_peak_increment_bytes"] > 0 for t in b), "zero original peak or invalid allocation counter")
        memory = [x["active_peak_increment_bytes"]/y["active_peak_increment_bytes"] for x,y in zip(a,b,strict=True)]
        elapsed = [x["seconds"]/y["seconds"] for x,y in zip(a,b,strict=True)]
        checks = compare_all(*(warm[i][arm] for arm in ARMS))
        good = all(exact(row) for row in [checks, *paired[i]]) and all(
            r["same_arm_repeat"]["bits_equal"] == 8 for arm in ARMS for r in entries[arm]
        )
        out.append(meta | {"anonymous_ordinal": i, "median_prompt_tokens": median(map(len, tokens)),
                           "wall_and_peak_records": entries, "paired_readout_checks": paired[i],
                           "warm_readout_checks": checks, "exact": good, "paired_peak_ratios": memory,
                           "paired_elapsed_ratios": elapsed, "median_peak_ratio": median(memory),
                           "median_elapsed_ratio": median(elapsed)})
    return out


def run_timing(model, out, plan, lock):
    cases, coords, expected = select_natural(plan, lock)
    receipt = read(NATURAL_RECEIPT)
    require(coords == read(NATURAL) and receipt == expected | {"private_panel_sha256": digest(NATURAL)},
            "sealed natural positions changed")
    reader, ancestor = make_reader(plan, model)
    require(reader.runtime == read(FIXTURE)["runtime"], "timing runtime changed")
    natural = []
    for cell in coords:
        family, variant = cell["family"], cell["variant"]
        views = cases[f"{family}-{variant}"][cell["pair_position"]]["groups"][cell["group_position"]]
        natural.append(({"family": family, "variant": variant}, [x[0] for x in reader.encode(views,variant)]))
    cfg = plan["timing"]
    gen = timing(reader, generated(reader, ancestor, plan["generated"]), cfg["blocks"], cfg["seed"])
    run = timing(reader, natural, cfg["blocks"], cfg["seed"] + 1)
    memory, elapsed = ([row[f"median_{scope}_ratio"] for row in run] for scope in ("peak", "elapsed"))
    mem_count = sum(v <= .85 for v in memory)
    time_count = sum(v <= 1.10 for v in elapsed)
    fidelity = all(row["exact"] for row in gen + run)
    gates = {"exact": fidelity, "memory": median(memory) <= .85 and mem_count >= 9,
             "time": median(elapsed) <= 1.10 and time_count >= 9}
    report = {"execution_lock_sha256": lock, "runtime": reader.runtime, "natural_receipt": receipt,
              "natural_timing": run, "generated_timing": gen, "natural_median_peak_ratio": median(memory),
              "natural_median_elapsed_ratio": median(elapsed), "natural_quartets_passing_memory": mem_count,
              "natural_quartets_passing_elapsed": time_count, "gates": gates, "adoption": all(gates.values()),
              "old_score_or_gold_files_opened": 0}
    dump(out, report)
    print(json.dumps({"gates": gates, "adoption": report["adoption"],
                      "peak_ratio": median(memory), "elapsed_ratio": median(elapsed)}, sort_keys=True))


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fixture", "seal", "time"))
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    plan, lock = verify_source()
    if args.mode == "fixture":
        require(args.model, "supply the locked model")
        fixture(args.model, plan, lock)
    elif args.mode == "seal":
        _, rows, receipt = select_natural(plan, lock)
        dump(NATURAL, rows)
        dump(NATURAL_RECEIPT, receipt | {"private_panel_sha256": digest(NATURAL)})
        print("Independent natural panel sealed after generated admission.")
    else:
        require(args.model and args.output, "supply locked model and new output")
        run_timing(args.model, args.output, plan, lock)


if __name__ == "__main__":
    main()
