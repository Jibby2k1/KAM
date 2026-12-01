"""Compare exact visible routing with a frozen game's numeric payload read."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from grade import primary_summary, score_panel
from score import MetalReader, digest, load, read_panel, save

HERE=Path(__file__).resolve().parent
PANELS=("development-primary","test-primary")
BASE_AGGREGATE="fe16881d52880d10517f347e009da239564daeb2ce08c11f99ae6effd216af19"
ADMISSION="dd3cb98b5e185f4f0aa69b2cd44a1ba311fc22e4a25fd14d900cd94274a9a17e"
KEYS=("Date","Away","Home","Slot")
MODES=("selected_line","runs_only")


def visible_fields(raw,names):
    pieces=raw.split("; ")
    result=dict(x.split("=",1) for x in pieces)
    assert tuple(result)==tuple(names) and len(pieces)==len(result)
    return result


def choose(prompt):
    header,ok,rest=prompt.partition("\nRecords\n")
    raw,ok2,suffix=rest.partition("\nQuery\n")
    query,ok3,answers=suffix.partition("\n")
    assert ok and ok2 and ok3 and len(raw.splitlines())==2
    desired=visible_fields(query,(*KEYS,"Role"))
    records=[(line,visible_fields(line,(*KEYS,"AwayRuns","HomeRuns"))) for line in raw.splitlines()]
    selected=[(line,z) for line,z in records if all(z[k]==desired[k] for k in KEYS)]
    if len(selected)!=1:
        raise ValueError("Visible typed key did not identify exactly one record")
    line,box=selected[0]
    assert all(box[k].isdigit() for k in ("AwayRuns","HomeRuns"))
    assert desired["Role"] in ("winner","loser") and desired["Slot"] in ("1","2")
    simple=("Use only the shown run totals. The team with the larger total wins.\n"
            f"Runs\n{box['Away']}: {box['AwayRuns']}\n{box['Home']}: {box['HomeRuns']}\n"
            f"Which team was the {desired['Role']}?\n{answers}")
    direct=header+ok+line+ok2+suffix
    return direct,simple


def fixture():
    record="Date=1999-01-03; Away=AAA; Home=BBB; Slot=1; AwayRuns=2; HomeRuns=1"
    other="Date=1999-01-03; Away=AAA; Home=BBB; Slot=2; AwayRuns=0; HomeRuns=5"
    suffix="\nQuery\nDate=1999-01-03; Away=AAA; Home=BBB; Slot=1; Role=winner\nA. AAA\nB. BBB"
    h="Use the records.\nRecords\n"
    selected,payload=choose(h+record+"\n"+other+suffix)
    assert selected==h+record+suffix
    assert "\nAAA: 2\nBBB: 1\n" in payload and payload.endswith("A. AAA\nB. BBB")
    assert (selected,payload)==choose(h+other+"\n"+record+suffix)
    for bad in (h+record+"\n"+record+suffix,h+record+"\n"+other+suffix.replace("1999-01-03","1999-01-04")):
        try:
            choose(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Selected a missing or nonunique key")
    print("Checked the exact single-line transformation and missing or duplicate guard.",flush=True)


def parent_lock(source):
    assert digest(source/"aggregate.json")==BASE_AGGREGATE and digest(source/"reader-receipt.json")==ADMISSION
    pinned=load(source/"trial-lock.json")
    before=load(source/"score-seal.json")
    assert not before["gold_read"] and before["raw_sha256"]["untouched"]==digest(source/"private-untouched.json")
    return pinned,before


def score(source,work,loader,model):
    fixture()
    pinned,before=parent_lock(source)
    assert pinned["loaders"]["metal"]==digest(loader)
    reader=MetalReader(loader, model)
    panels={}
    count=0
    for pane in PANELS:
        p=source/"blind"/f"{pane}.json"
        assert digest(p)==pinned["blind"][pane]
        waves={mode:[] for mode in MODES}
        for row in load(p):
            alternate={mode:[] for mode in MODES}
            for view in row["views"]:
                direct,runs=choose(view["prompt"])
                for mode,prompt in zip(MODES,(direct,runs),strict=True):
                    alternate[mode].append({**view,"prompt":prompt})
                count+=1
            for mode in MODES:
                waves[mode].append({**row,"views":alternate[mode]})
        assert all(len(rows)==20 for rows in waves.values())
        panels[pane]={mode:read_panel(reader,rows,2)[0] for mode,rows in waves.items()}
        print("Scored",pane,flush=True)
    assert count==640
    save(work/"private-projection-scores.json",panels)
    save(work/"seal.json",{"inputs":pinned["blind"],"protocol_sha256":digest(HERE/"protocol.json"),
                            "runner_sha256":digest(Path(__file__)),"old_score_seal_sha256":digest(source/"score-seal.json"),
                            "new_scores_sha256":digest(work/"private-projection-scores.json"),"truth_read":False})


def grade(source,work):
    pinned,before=parent_lock(source)
    receipt=load(work/"seal.json")
    assert not receipt["truth_read"] and receipt["inputs"]==pinned["blind"]
    assert receipt["protocol_sha256"]==digest(HERE/"protocol.json") and receipt["runner_sha256"]==digest(Path(__file__))
    assert receipt["old_score_seal_sha256"]==digest(source/"score-seal.json")
    assert receipt["new_scores_sha256"]==digest(work/"private-projection-scores.json")
    baseline=load(source/"private-untouched.json")
    fresh=load(work/"private-projection-scores.json")
    table={}
    decisions={}
    for pane in PANELS:
        parent=fresh[pane]
        blinded_path=source/"blind"/f"{pane}.json"
        assert digest(blinded_path)==pinned["blind"][pane]
        models={"full":baseline,**{m:{"panels":{pane:v}} for m,v in parent.items()}}
        gold,matching,metrics=score_panel(source,pane,pinned,{pane:load(blinded_path)},models)
        table[pane]={m:primary_summary(result,gold,matching) for m,result in metrics.items()}
        if pane=="test-primary":
            field="strict_all_eight_order_specific"
            ids=[k for k,v in gold.items() if v["source_type"]=="reversal"]
            decisions={m:np.asarray([value[k][field] for k in ids],dtype=np.int8) for m,value in metrics.items()}
    paired=decisions["selected_line"]-decisions["full"]
    assert paired.size==12
    index=np.random.default_rng(882191).integers(0,12,(8192,12))
    ci=np.quantile(paired[index].mean(-1),(.025,.975)).tolist()
    delta=float(paired.mean())
    save(work/"aggregate.json",{"panels":table,"source_trial_sha256":digest(source/"trial-lock.json"),
                                "diagnostic_seal_sha256":digest(work/"seal.json"),
                                "primary":{"delta":delta,"interval":ci,"pass":delta>=.25 and ci[0]>0}})
    print({"delta":delta,"interval":ci},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fixture","score","grade"))
    for arg in ("source","work","loader","model"):
        p.add_argument(f"--{arg}",type=Path)
    a=p.parse_args()
    if a.stage=="fixture":
        fixture()
    elif a.stage=="score":
        a.work.mkdir(mode=0o700)
        score(a.source,a.work,a.loader,a.model)
    else:
        grade(a.source,a.work)
