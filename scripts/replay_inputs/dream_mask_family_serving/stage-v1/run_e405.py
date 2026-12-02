"""Preserve the original full-visible vs padded attention family in a ready window."""
from argparse import ArgumentParser
from collections import defaultdict
from importlib import import_module
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter


HERE=Path(__file__).resolve().parent
STUDY="kam-e405-dream-preserve-mask-family-v1"
E384_STAGE="651c0844223a40017d018e9a534ee7ee50874f57265d1a75d5a7af41c3ab28f9"
E384_POLICY="79c388591b6bc526713d6d32a516cae144886aa77ee625f8e2e5b0283d68f049"
E384_INT="1d9c72ce100a7da8b3e18b79383fcc2754799b4e819369cbeeaa76fe2256ca69"
E401="d3ce50cb88454e72d4635006d58d03f8feb52cc781dea57b1ccdac6ee782230f"
BATCH=8


def require(condition,message):
    if not condition:
        raise ValueError(message)


def plan(c, wire):
    groups={}
    for mode,width,real,physical in c.batches(wire,"letters"):
        visible=all(len(row["tokens"])==width for row in physical)
        require(len(physical)==BATCH and real and all(len(row["tokens"])<=width for row in physical),
                "original mask family cannot be resolved")
        for row in real:
            key=row["ordinal"],mode
            require(key not in groups,"original family identity reused")
            groups[key]=width,row,visible
    return groups


def padded_packs(real,size):
    short=[r for r in real if len(r["tokens"])<size]
    full=[r for r in real if len(r["tokens"])==size]
    require(len(short)+len(full)==len(real) and real and size>=4,"wrong padded batch input")
    n=max((len(real)+BATCH-1)//BATCH,(len(full)+BATCH-2)//(BATCH-1))
    occupied=min(len(short),n)
    packs=[[row] for row in short[:occupied]]+[[] for _ in range(n-occupied)]
    queue=iter((*full,*short[occupied:]))
    for pack in packs:
        for row in range(BATCH-1):
            item=next(queue,None)
            if item is None:
                break
            pack.append(item)
    require(next(queue,None) is None and sum(map(len,packs))==len(real) and all(packs),"padded planner lost a real row")
    return packs


def generate_short(row,size):
    tokens=row["tokens"]
    fillers=[(451,198,362,25)[i%4] for i in range(size-1)]
    if tokens[0]==128000:
        fillers[0]=128000
    return dict(row,tokens=fillers)


def batch_groups(rows,size,visible):
    if visible:
        require(all(len(item["tokens"])==size for item in rows),"left-padded row cannot use original all-visible lane")
        groups=[rows[i:i+BATCH] for i in range(0,len(rows),BATCH)]
    else:
        groups=padded_packs(rows,size)
    for group in groups:
        active=len(group)
        filler=group[0]
        if not visible and not any(len(item["tokens"])<size for item in group):
            require(active<BATCH,"padded batch has no dummy carrier capacity")
            filler=generate_short(group[0],size)
        physical=group+[filler]*(BATCH-active)
        require(len(physical)==BATCH and all(len(item["tokens"])==size for item in physical) is visible,
                "physical batch mask does not preserve its signature")
        yield group,physical


def layout(source,reader,bins,ordinals,mode,clocks):
    by_family=defaultdict(list)
    for index in ordinals:
        size,row,visible=bins[index,mode]
        by_family[size,visible].append(row)
    output={}
    for (size,visible),rows in sorted(by_family.items()):
        rows.sort(key=lambda item:(len(item["tokens"]),item["ordinal"]))
        for real,physical in batch_groups(rows,size,visible):
            scores,seconds,_=reader.timed(physical,size,mode)
            require(len(scores)==BATCH and isfinite(seconds) and seconds>0,"invalid timed family batch")
            clocks["model_batch_s"]+=seconds
            clocks["forwards"]+=1
            clocks["physical_slots"]+=BATCH
            clocks["active_layouts"]+=len(real)
            clocks["all_visible_forwards"]+=int(visible)
            clocks["masked_forwards"]+=int(not visible)
            for row,value in zip(real,scores[:len(real)],strict=True):
                output[row["ordinal"]]=source.alignment(mode,value)
    require(set(output)==set(ordinals),"mask-preserving schedule changed active membership")
    return output


def read_stage(args):
    sys.path.insert(0,str(args.e384_stage.resolve()))
    source=import_module("run_e384")
    require(Path(source.__file__).resolve()==args.e384_stage.resolve()/"run_e384.py","E384 reader shadowed")
    source.ensure_stage(args.e384_stage,"E384_STAGE.sha256",E384_STAGE)
    source.ensure_stage(HERE,"E405_STAGE.sha256",args.stage_sha256)
    root=source.ensure_stage(args.e361,"E361_COMPUTE.sha256",source.E361_MANIFEST)
    common=source.checked_import(root,"common_e361")
    gpu=source.checked_import(root,"reader_e361")
    policy=source.checked_import(source.ensure_stage(args.policy_source,"E384_POLICY.sha256",E384_INT),"integer_stop_e384")
    reference=source.checked_import(source.ensure_stage(args.reference_source,"E371_STAGE.sha256",source.E371),"policy_e371")
    earlier,_=common.read_doc(args.e401_terminal,65536,E401)
    require(earlier["passes_geometry_signature"] is True and earlier["generated_geometry_matched_native_diff_cases"]==50
            and earlier["original_vs_window_native_changes"]==50,"E401 evidenced mask premise differs")
    return source,common,gpu,policy,reference


def run(args):
    source,common,gpu,policy,reference=read_stage(args)
    trace={}
    def archived(c,wire):
        started=perf_counter()
        grid=plan(c,wire)
        require(len(grid)==6*source.QUESTIONS,"original native mask census incomplete")
        trace.update(seconds=perf_counter()-started,rows=len(grid),all_visible_rows=sum(r[2] for r in grid.values()))
        return grid
    source.row_plan=archived
    source.read_layout=lambda reader,bins,ordinals,mode,clocks: layout(source,reader,bins,ordinals,mode,clocks)
    args.policy_sha256=E384_POLICY
    args.policy_source_sha256=E384_INT
    results=source.main_run(args,common,gpu,policy,reference)
    baseline=results["wall_time_pair"]["six"]["all_windows_wall_s"]
    new=results["wall_time_pair"]["staged"]["all_windows_wall_s"]
    adjusted=1-(new+trace["seconds"])/baseline
    latency_tail=1-results["wall_time_pair"]["staged"]["p95_window_wall_s"]/results["wall_time_pair"]["six"]["p95_window_wall_s"]
    require(isfinite(adjusted) and isfinite(latency_tail),"mask-preserving clock outside domain")
    report=results|{"study":STUDY,"parent_E384_stage_sha256":E384_STAGE,"E401_terminal_sha256":E401,
                    "planning":trace,"adjusted_wall_saving":adjusted,"p95_window_saving":latency_tail,
                    "passes_joint_exactness_and_timing":results["all_prespecified_fidelity_checks_pass"]
                    and adjusted>=.20 and latency_tail>0}
    raw=common.encode(report)
    with args.output.open("xb") as file:
        file.write(raw)
    print(source.digest(raw))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("e384-stage","e401-terminal","e361","e350","e346","e334","e314","model","blind","source-qualification",
                 "old-results","policy","policy-source","reference-source","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--slot",type=int,choices=range(7),required=True)
    run(parser.parse_args())
