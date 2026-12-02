"""Replay two DREAM ready windows under compatible mixed-layout batching."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

E405 = "f3a226f263a1c20c572a95b1d001d6cc81eb8f2f25a847342b261a12460df823"
E413 = "73492f79ea9e29933658b40e59360aa6fda0a5ae7f35841c04885acfa5e3fee8"
SEALS = {0:"ffdfde65e443519b74c87efd72cf3c57cb410262bebd6182e907b431fb060f66",
         2:"0df1d4cca1d95f1fef93e8795862a0f6e6ac824f93feea416430428801abbc9c"}
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pool(source, parent, reader, bins, ids, modes, counts):
    groups = defaultdict(list)
    result = {}
    for mode in modes:
        for idx in ids:
            width, row, visible = bins[idx, mode]
            groups[width, visible].append(row)
    for (width, visible), rows in sorted(groups.items()):
        rows.sort(key=lambda row: (len(row["tokens"]), row["ordinal"], row["mode"]))
        for real, physical in parent.batch_groups(rows, width, visible):
            logits, _seconds, _values = reader.timed(physical, width, modes[0])
            require(len(logits)==8, "invalid combined-layout score shape")
            counts["forwards"] += 1
            counts["visible" if visible else "padded"] += 1
            for row, score in zip(real, logits[:len(real)], strict=True):
                mode = row["mode"]
                k = row["ordinal"], mode
                require(k not in result, "combined layout repeated an identity")
                result[k] = source.alignment(mode, score)
    require(len(result)==len(ids)*len(modes), "combined layout score identity coverage")
    return result


def evaluate(source, parent, reader, bins, arm, ids, policy, beta, radius):
    started = perf_counter()
    clock = Counter()
    modes, active = source.LAYOUTS, list(ids)
    initial = modes if arm=="six" else modes[:3]
    staged_scores = pool(source,parent,reader,bins,active,initial,clock)
    observed = {i:[staged_scores[i,mode] for mode in initial] for i in active}
    if arm=="six":
        decisions = {i:(source.fully_pooled(observed[i]),6) for i in active}
    else:
        decisions, states = {}, {}
        for index in range(2, len(modes)):
            if not active:
                break
            output = pool(source,parent,reader,bins,active,[modes[index]],clock) if index>2 else None
            pending = []
            for i in active:
                if index == 2:
                    states[i] = policy.start(observed[i], beta, radius)
                else:
                    score = output[i,modes[index]]
                    observed[i].append(score)
                    states[i] = policy.append(states[i], score)
                decision = policy.decide(states[i])
                if decision is None:
                    pending.append(i)
                else:
                    decisions[i] = decision
            active = pending
        require(not active, "combined staged reader did not settle")
    require(len(decisions)==len(ids), "combined staged reader lost actions")
    return (observed, decisions, {"ready_window_s":perf_counter()-started,
             "forwards":clock["forwards"],"all_visible_forwards":clock["visible"],
             "masked_forwards":clock["padded"]})


def run(a):
    import torch

    sys.path.insert(0,str(a.e405_stage.resolve()))
    parent=import_module("run_e405")
    require(Path(parent.__file__).resolve()==a.e405_stage/"run_e405.py","inherited code shadowed")
    a.stage_sha256=E405
    source, common, gpu, policy, reference = parent.read_stage(a)
    source.ensure_stage(HERE,"E414_STAGE.sha256",a.e414_sha256)
    e413,_=common.read_doc(a.e413,65536,E413)
    require(e413["verified_exact_original_per_window_family_counts"]==224 and not e413["hardware_timed"],
            "cross-layout census did not qualify")
    e405,_=common.read_doc(a.e405_terminal,65536,SEALS[a.slot])
    require(e405["all_prespecified_fidelity_checks_pass"],"same-reader E405 was not exact")
    a0,e_stock,base=common.inherit(a)
    cfg_api, engine, load, adapters=base.load_parent(a.e314)
    cfg=cfg_api.plan()
    engine.require_runtime(cfg,torch)
    assignment=base.assigned(cfg)
    names=tuple(cfg_api.model_key(item) for item in assignment)
    require(names==common.CHECKPOINTS and names[a.slot]==e405["reader"], "reader identity")
    base.verify_tokenizer(a.model/"model",cfg["tokenizer_files"])
    receipt,_=common.read_doc(a.blind/"reader-receipt.json",65536,source.E361_LETTERS)
    common.validate_receipt(receipt,"letters",base.TOKENIZER_FILES)
    qualified,_=common.read_doc(a.source_qualification,65536,source.E361_QUAL)
    require(not qualified["gold_accessed"] and qualified["reader_receipt_sha256"]==source.E361_LETTERS,
            "archived qualification state changed")
    old=qualified["readers"][a.slot]
    fitted,_=common.read_doc(a.policy,8192,parent.E384_POLICY)
    require(tuple(fitted["reader_names"])==names and fitted["fit_and_calibration_only"],"old policy binding")
    beta,radius=Fraction(fitted["betas"][a.slot]),Fraction(fitted["radius"])
    model,tok,stack,actual=load.load_checkpoint(a.model,*assignment[a.slot])
    try:
        started=perf_counter()
        engine.authenticate_loaded(cfg,model,tok,actual,cfg_api.pins(cfg)[names[a.slot]])
        require(actual["adapter_sha256"]==old["adapter_sha256"] and
                source.digest(actual["model_fingerprints"].encode())==old["model_fingerprints_sha256"],
                "model did not match archive")
        reader=a0.reader_class(e_stock)(model,stack,tok,torch,adapters.mixed_precision,
                                      receipt["letter_token_ids"],base)
        torch.cuda.reset_peak_memory_stats()
        memory=lambda: engine.memory(torch)
        generated=gpu.generated(reader,e_stock,receipt,started,memory)
        require(generated["passed"],"same-meter generated check failed")
        wire,_=common.read_doc(a.blind/"blind-wire.json",common.MAX_WIRE,receipt["blind_wire_sha256"])
        common.validate_wire(wire,receipt,"letters",tok=tok)
        bins=parent.plan(common,wire)
        archive,_=common.read_doc(a.old_results/f"run-{a.slot:02d}"/"predictions.json",
                                  32*1024*1024,old["predictions_sha256"])
        historic={(row["ordinal"],row["mode"]):source.alignment(row["mode"],row["logits"])
                  for row in archive["rows"]}
        require(historic.keys()==bins.keys() and len(archive["rows"])==len(bins),"archive roster changed")
        source.read_layout=lambda rd, bn, ids, mode, clock: parent.layout(source,rd,bn,ids,mode,clock)
        total=Counter()
        clocks=[]
        for window in (0,7):
            ids=tuple(range(window*source.WINDOW,min((window+1)*source.WINDOW,source.QUESTIONS)))
            for arm in ("six","staged"):
                order=("separate","pooled") if (window+(arm=="staged")+a.slot)%2==0 else ("pooled","separate")
                records={}
                for kind in order:
                    torch.cuda.synchronize()
                    observed,decisions,clock=(source.evaluate(reader,bins,arm,ids,policy,beta,radius)
                        if kind=="separate" else evaluate(source,parent,reader,bins,arm,ids,policy,beta,radius))
                    records[kind]=clock
                    for ordinal in ids:
                        exact=[historic[ordinal,mode] for mode in source.LAYOUTS]
                        action=(source.fully_pooled(exact),6) if arm=="six" else reference.act(
                            lambda j: tuple(map(Fraction,exact[j])),beta,radius)
                        total[f"{arm}_{kind}_triplets"]+=len(observed[ordinal])
                        total[f"{arm}_{kind}_triplet_mismatches"]+=sum(
                            not source.exact_logits(z,ref) for z,ref in zip(observed[ordinal],exact))
                        total[f"{arm}_{kind}_action_mismatches"]+=decisions[ordinal]!=action
                old_clock=e405["clock_windows"][window][arm]
                require(all(records["separate"][key]==old_clock[key] for key in
                            ("forwards","all_visible_forwards","masked_forwards")), "separate count failed")
                require(records["pooled"]["forwards"]<=records["separate"]["forwards"],"pooled forwards rose")
                clocks.append({"window":window,"arm":arm,"order":order,"clocks":records})
        result={"study":"kam-e414-dream-compatible-layout-pooling-scout",
                "slot":a.slot,"model_key":names[a.slot],"stage_sha256":a.e414_sha256,
                "E413_census_sha256":E413,"E405_scout_terminal_sha256":SEALS[a.slot],
                "clocks":clocks,"census":dict(total),"memory":memory(),
                "passes_exact":all(v==0 for k,v in total.items() if k.endswith("mismatches")),
                "native_gold_or_rows_exported":False}
        raw=common.encode(result)
        with a.output.open("xb") as handle:
            handle.write(raw)
        print(sha256(raw).hexdigest())
    finally:
        stack.close()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("e405-stage","e384-stage","e401-terminal","e361","e350","e346","e334","e314","model","blind",
                "source-qualification","old-results","policy","policy-source","reference-source","e413",
                "e405-terminal","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--slot",type=int,choices=tuple(SEALS),required=True)
    parser.add_argument("--e414-sha256",required=True)
    run(parser.parse_args())
