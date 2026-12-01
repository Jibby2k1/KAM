#!/usr/bin/env python3
"""Bounded generated-token prefix-overlap sweep with exact raw A/B gates."""

from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
from statistics import median

import numpy as np


BASE = Path(__file__).resolve().parent
PRIOR = BASE.parent / "native_prefix_lowcopy"
FULL, SHARED = "full-batch", "generic-one-shot"
ARMS = (FULL, SHARED)


def load_prior():
    spec = importlib.util.spec_from_file_location("prior_lowcopy", PRIOR / "lowcopy.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


source = load_prior()
read, dump, require, digest = source.read, source.dump, source.require, source.digest


def verified():
    p = BASE / "protocol.json"
    lock = BASE / "execution-lock.json"
    plan = read(p)
    require(read(BASE / "design-lock.json")["protocol_sha256"] == digest(p), "generated plan mismatch")
    for name, committed in read(lock)["files"].items():
        require(digest(BASE / name) == committed, "implementation lock mismatch")
    files = {
        "lowcopy_source_sha256": "lowcopy.py", "lowcopy_protocol_sha256": "protocol.json",
        "lowcopy_execution_lock_sha256": "execution-lock.json",
        "lowcopy_generated_fixture_sha256": "fixture.json", "lowcopy_timing_aggregate_sha256": "aggregate.json",
    }
    for key, name in files.items():
        require(digest(PRIOR / name) == plan["ancestor"][key], "immutable antecedent closure mismatch")
    old, _ = source.verify_source()
    return plan, old, digest(lock)


def cache_type(mx, parent):
    class BatchOneShot(parent):
        def __init__(self, pk, pv, offset, batch):
            super().__init__()
            require(batch in (2, 4, 8) and offset > 0
                    and pk.shape[0] == pv.shape[0] == 1 and pk.shape[2] == pv.shape[2] == offset,
                    "wrong shared prefix cache shape")
            self.offset, self.batch = offset, batch
            self.shared_k, self.shared_v = pk, pv

        def update_and_fetch(self, k, v):
            pk, pv = self.shared_k, self.shared_v
            require(pk is not None and pv is not None, "one-shot continuation already consumed")
            require(k.dtype == pk.dtype and v.dtype == pv.dtype and k.shape[0] == v.shape[0] == self.batch
                    and k.shape[2] == v.shape[2] > 0 and k.shape[1::2] == pk.shape[1::2]
                    and v.shape[1::2] == pv.shape[1::2], "incompatible active suffix")
            self.keys = mx.concatenate((mx.broadcast_to(pk, (self.batch, *pk.shape[1:])), k), axis=2)
            self.values = mx.concatenate((mx.broadcast_to(pv, (self.batch, *pv.shape[1:])), v), axis=2)
            self.offset += k.shape[2]
            self.shared_k = self.shared_v = None
            return self.keys, self.values
    return BatchOneShot


class SweepReader:
    def __init__(self, model, plan):
        self.reader, self.ancestor = source.make_reader(plan, model)
        self.mx = self.reader.mx
        self.branch = cache_type(self.mx, self.reader.kv_type)

    def score(self, job, arm):
        if arm == FULL:
            return self.reader.score(job, FULL)
        require(arm == SHARED, "unregistered timing arm")
        p = self.ancestor.common_prefix(job)
        live = self.reader.make_cache(self.reader.model)
        require(all(type(item) is self.reader.kv_type for item in live), "ancestral prefill cache differs")
        self.reader.model.model(self.reader.matrix([job[0][:p]]), cache=live)
        branches = []
        for item in live:
            k, v, offset = item.state
            require(offset == p, "layer position drift")
            branches.append(self.branch(k[..., :p, :], v[..., :p, :], p, len(job)))
        return self.reader.read([v[p:] for v in job], cache=branches)

    def timed(self, job, arm):
        return type(self.reader).timed(self, job, arm)


def fill(values, size, offset=0):
    require(size >= 0 and len(values), "token padding source is empty or invalid")
    return [values[(offset + i) % len(values)] for i in range(size)]


def token_panel(plan, chat, shared, suffix, markers):
    cfg = plan["input_recipe"]
    start, end = cfg["prompt_start_tokens_from_original_generated_chat"], cfg["tail_tokens_from_original_generated_chat"]
    require(len(set(markers)) == len(markers) == 8 and len(chat) > start + end, "invalid generated token prototypes")
    output = []
    for cell in plan["cells"]:
        b, t, p = (cell[key] for key in ("batch", "total_tokens", "shared_tokens"))
        prefix = chat[:start] + fill(shared, p-start)
        rows = [prefix + [markers[i]] + fill(suffix, t-p-1-end, i*7) + chat[-end:] for i in range(b)]
        require(p > 0 and t > p and len(set(tuple(r) for r in rows)) == b
                and all(len(r) == t and r[:p] == prefix for r in rows)
                and len({r[p] for r in rows}) == b, "registered prefix geometry failed")
        output.append((cell, rows))
    return output


def model_inputs(sweep, plan):
    cfg = plan["input_recipe"]
    template = sweep.reader.encode(sweep.ancestor.generated(), "anonymized")[0][0]
    tokenizer = sweep.reader.tokenizer
    word = lambda text: tokenizer.encode(text, add_special_tokens=False)
    tokens = token_panel(plan, template, word(cfg["shared_text"]), word(cfg["suffix_text"]),
                         [word(v)[-1] for v in cfg["branch_lexical_seeds"]])
    require(all(sweep.ancestor.common_prefix(rows) == registration["shared_tokens"] for registration, rows in tokens),
            "actual prefix does not match locked geometry")
    return tokens


def raw_fixture(sweep):
    mx, base = sweep.mx, sweep.reader
    rng = np.random.default_rng(951037)

    def tensor(batch, length):
        a = rng.standard_normal((batch, 4, length, 16), dtype=np.float32)
        a.reshape(-1)[::101] = np.float32(-0.0)
        return mx.array(a).astype(mx.bfloat16)

    def mismatch(a, b):
        x, y = (np.asarray(t.view(mx.uint16)) for t in (a, b))
        return int(np.count_nonzero(x != y))

    out = []
    for batch in (2, 4, 8):
        for p,s in ((63,31),(257,257)):
            k, v, sk, sv = (tensor(b,l) for b,l in ((1,p),(1,p),(batch,s),(batch,s)))
            original = base.kv_type()
            original.state = (mx.repeat(k,batch,axis=0), mx.repeat(v,batch,axis=0), p)
            new = sweep.branch(k,v,p,batch)
            expected = original.update_and_fetch(sk,sv)
            observed = new.update_and_fetch(sk,sv)
            prior = None
            if batch == 4:
                old = base.oneshot(k,v,p)
                prior = sum(mismatch(a,b) for a,b in zip(old.update_and_fetch(sk,sv), observed, strict=True))
            out.append({
                "batch":batch, "prefix":p, "suffix":s, "raw_elements":sum(x.size for x in observed),
                "raw_changes_to_repeated":sum(mismatch(a,b) for a,b in zip(expected,observed,strict=True)),
                "raw_changes_to_pinned_oneshot_when_batch4":prior,
                "position_and_active_capacity_exact":new.offset == original.offset == new.keys.shape[2] == new.values.shape[2] == p+s,
            })
    return out


def check(ref, result):
    require(ref.shape == result.shape and len(ref.shape) == 2 and ref.shape[1] == 2
            and ref.dtype == result.dtype == np.float32 and np.isfinite(ref).all() and np.isfinite(result).all(),
            "invalid float32 reader output")
    margins = [np.sign(t[:,0]-t[:,1]) for t in (ref,result)]
    return {
        "AB_bits_equal":int(np.count_nonzero(ref.view(np.uint32)==result.view(np.uint32))),
        "AB_elements":ref.size,
        "choice_or_tie_changes":int(np.count_nonzero(margins[0]!=margins[1])),
    }


def bit_exact(report):
    return report["AB_bits_equal"] == report["AB_elements"] and report["choice_or_tie_changes"] == 0


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--check-design-only", action="store_true")
    args = cli.parse_args()
    plan, ancestor, lock = verified()
    if args.check_design_only:
        shape = token_panel(plan,list(range(50)),[3,4],[5,6,7],list(range(70,78)))
        require(len(shape)==8, "unregistered design size")
        a = np.array([[3.,3.],[1.,0.]],dtype=np.float32)
        b = np.array([[3.,2.],[1.,0.]],dtype=np.float32)
        require(bit_exact(check(a,a)) and not bit_exact(check(a,b)), "choice/tie or bit checks flawed")
        print("Locked source, eight exact token shapes, and pure CPU bit/tie fixtures verified.")
        return
    require(args.model and args.output, "declare a pinned local model and new receipt path")
    sweep = SweepReader(args.model, ancestor)
    raw = raw_fixture(sweep)
    jobs = model_inputs(sweep, plan)
    reference = [{arm:sweep.score(inputs,arm) for arm in ARMS} for _,inputs in jobs]
    warm = [check(ref[FULL],ref[SHARED]) for ref in reference]
    admitted = all(bit_exact(item) for item in warm) and all(
        item["raw_changes_to_repeated"] == 0 and item["position_and_active_capacity_exact"]
        and item["raw_changes_to_pinned_oneshot_when_batch4"] in (None,0) for item in raw
    )
    report = {"execution_lock_sha256":lock,"runtime":sweep.reader.runtime,"raw_cache_boundary":raw,
              "warm_admission":admitted,"timed_cells":0,"natural_inputs_read":0}
    if not admitted:
        report["verification_only"] = [shape | {"warm":r} for (shape,_),r in zip(jobs,warm,strict=True)]
        dump(args.output,report)
        print("Generated parity gate stopped timing.")
        return
    trace = [{arm:[] for arm in ARMS} for _ in jobs]
    paired = [[] for _ in jobs]
    cfg = plan["timing"]
    rng = np.random.default_rng(cfg["order_seed"])
    for _ in range(cfg["paired_blocks"]):
        for i in rng.permutation(len(jobs)):
            call = {}
            for arm in rng.permutation(ARMS):
                output, metrics = sweep.timed(jobs[i][1],arm)
                call[arm] = output
                trace[i][arm].append(metrics|{"compared_with_warm_same_arm":check(reference[i][arm],output)})
            paired[i].append(check(call[FULL],call[SHARED]))
    rows = []
    for (cell,_),before,checks,logs in zip(jobs,warm,paired,trace,strict=True):
        a,b = logs[SHARED],logs[FULL]
        require(all(x["active_peak_increment_bytes"]>0 for x in b), "reference peak increment is zero")
        lat = [x["seconds"]/y["seconds"] for x,y in zip(a,b,strict=True)]
        mem = [x["active_peak_increment_bytes"]/y["active_peak_increment_bytes"] for x,y in zip(a,b,strict=True)]
        exact = all(bit_exact(t) for t in checks) and all(bit_exact(t["compared_with_warm_same_arm"]) for arm in ARMS for t in logs[arm])
        speed = median(lat)<=.90 and sum(x<=.90 for x in lat)>=5
        memory = median(mem)<=1.25
        rows.append(cell|{"warm":before,"timed_raw_output_checks":checks,"timing_by_arm":logs,
                          "paired_elapsed_ratios":lat,"paired_peak_ratios":mem,"median_elapsed_ratio":median(lat),
                          "median_peak_ratio":median(mem),"exact_bits_and_choices":exact,"time_gate":speed,
                          "memory_gate":memory,"practical_cell_gate":exact and speed and memory})
    held = [row for row in rows if row["batch"]>=4 and row["shared_tokens"]*4>=row["total_tokens"]*3]
    report.update(timed_cells=len(rows),cells=rows,descriptive_high_overlap_gate=all(r["practical_cell_gate"] for r in held))
    dump(args.output,report)
    print(json.dumps({"timed_cells":len(rows),"passing_cells":sum(x["practical_cell_gate"] for x in rows),
                      "high_overlap_consistent":report["descriptive_high_overlap_gate"]},sort_keys=True))


if __name__=="__main__":
    main()
