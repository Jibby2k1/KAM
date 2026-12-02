"""Offline generated sign, replay, same-budget and abstention fixtures."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from method_e390 import (
    Card, Evaluation, K, MALFORMED, METHODS, cards_from_prefix, evaluate_role, grade, query,
    resolve, routed, utc,
)
from replay_e390 import PROTOCOL, confirmed_only, execute, load_inherited, replication_confirmation, safe_bytes


def generated_body(p, name, start):
    versions = [f"1.0.{i}" for i in range(18)]
    major_floors = [6,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,9]
    rows = []
    for i,(identity, required) in enumerate(zip(versions, major_floors, strict=True)):
        rows.append({"filename": name.replace("-", "_")+"-"+identity+"-py3-none-any.whl",
                     "upload-time": utc(start+ i*p.DAY*10), "size": 1, "hashes": {"sha256":"a"*64},
                     "requires-python": f">=3.{required}" if i != 15 else None,
                     "url": "https://example.invalid/generated", "yanked": False})
    extra = {"filename": name.replace("-", "_")+"-1.1.0.tar.gz",
             "upload-time": utc(start+p.DAY*175), "size":1,"hashes":{},"url":"https://example.invalid/",
             "requires-python":">=3.7","yanked":True}
    rows.append(extra)
    versions.append("1.1.0")
    return {"name":name,"meta":{"api-version":"1.4","_last-serial":123},"versions":versions,"files":rows}


def project_row(modules,p, frame, role, name, i):
    _, prefix, _, _, capture = modules
    start = p.utc_us(frame["roles"][role]["anchor_start_utc_inclusive"]) + (i%2)*366*p.DAY
    doc = generated_body(p,name,start)
    raw = p.canonical(doc)
    states,_=p.project(raw,name,frame)
    typed = capture.private_project(doc,name,states,frame)
    files, states=prefix.rebuild(name,typed,frame)
    return raw,(files,states),typed


def generated_bank(modules,p,frame,role):
    _,prefix,_,_,_=modules
    enrolled=frame["roles"][role]
    table, bodies, typed = {}, {}, {}
    for i,row in enumerate(enrolled["projects"][:9]):
        name=row["name"]
        bodies[name],table[name],typed[name] = project_row(modules,p,frame,role,name,i)
    bank={name:prefix.cohort_prefix(files,states,enrolled,frame) for name,(files,states) in table.items()}
    return bank,table,bodies,typed


def check_policy(modules,frame):
    p, _, _, _, _ = modules
    probes = p.probe_versions(frame)
    now = p.utc_us("2024-06-07T12:34:56.900000Z")
    future = tuple(Card(f"4.0.{i}",now+(i+1)*p.DAY,now+(i+1)*p.DAY,1,0,(">=3.9",)) for i in range(15))
    base = Card("1.9.0",now-1,now-1,1,0,(">=3.12",))
    first = Card("1.10.0",now,now,1,0,(">=3.13",))
    obsolete = Card("2.0.0",now-100,now-100,0,1,())
    full=(base,first,obsolete)+future
    project_name="generated-chronology"
    text = query(project_name, utc(now))
    assert ">=3.13" not in text and "1.10.0" not in text
    for method in METHODS:
        boxed = routed(method,project_name,now,full,p)
        assert len(boxed)==K and len(set(c.version for c in boxed))==K
    assert resolve(full,now-1,frame,probes,p)==("exact","1.9.0",">=3.12")
    assert resolve(full,now,frame,probes,p)==("exact","1.10.0",">=3.13")
    for method in ("typed-time","calendar-recency"):
        got=grade(method,project_name,Evaluation(utc(now),"exact",("1.10.0",">=3.13"),("1.10.0",),full),frame,probes,p)
        assert got["joint-exact"] and got["support-retrieved"]
    wrong=grade("cutoff-blind-recency",project_name,Evaluation(utc(now),"exact",("1.10.0",">=3.13"),("1.10.0",),full),frame,probes,p)
    assert wrong["false-abstain"] and not wrong["support-retrieved"]
    corrupt=Card("8.9.0",None,now+p.DAY,1,0,(">=3.8",))
    got=grade("typed-time",project_name,Evaluation(utc(now),"unknown-opening-clock",None,("8.9.0",),full+(corrupt,)),frame,probes,p)
    assert got["correct-abstention"] and got["witness-present"] and got["reason-exact"]
    tie=Card("4.0.18",now,now+p.DAY,1,0,(">=3.7",))
    got=grade("typed-time",project_name,Evaluation(utc(now),"equal-release-clock",None,("1.10.0","4.0.18"),full+(tie,)),frame,probes,p)
    assert got["correct-abstention"] and got["witness-present"] and got["reason-exact"]
    for method in METHODS:
        got=grade(method,project_name,Evaluation(MALFORMED,"malformed-query-clock",None,(),full),frame,probes,p)
        assert got["correct-abstention"] and got["reason-exact"] and not got["witness-present"]


def check_rollups(modules,frame):
    p,_,_,e388,_ = modules
    got={}
    for role in ("commissioning","replication"):
        bank,raw,_,_=generated_bank(modules,p,frame,role)
        expected=p.capacity({name:contents[1] for name,contents in raw.items()},role,frame)
        states=confirmed_only(frame,role,raw,bank,p)
        report,safe_map=evaluate_role(role,frame,bank,states,expected,p)
        assert report["contributing_projects"]==expected["components"] and report["pairs"]==expected["pairs"]
        assert report["methods"]["typed-time"]["total"]["joint-exact"]==report["answerable_endpoints"]
        assert report["methods"]["typed-time"]["pair_complete"]==report["pairs"]
        assert report["methods"]["typed-time"]["project_equal_exact_pct"]==100.0
        assert report["controls"]["generated-bad-cutoff"]==len(safe_map)
        assert report["controls"]["natural-unresolved-declaration"]==len(safe_map)
        assert report["methods"]["typed-time"]["controls"]["generated-tied-opening"]["reason-exact"]==len(safe_map)
        for delta in report["paired_project_differences"].values():
            assert delta["exact"]["projects"]==report["contributing_projects"]
        got[role]=report
    assert got["commissioning"]["answerable_endpoints"]==got["replication"]["answerable_endpoints"]
    return got


if __name__ == "__main__":
    cli=ArgumentParser()
    cli.add_argument("--replication-stage",type=Path,required=True)
    cli.add_argument("--e388-stage",type=Path,required=True)
    args=cli.parse_args()
    assert len(safe_bytes())==4
    with patch("replay_e390.bind_owner",side_effect=AssertionError("native access")):
        try:
            execute(SimpleNamespace(authorize="wrong",expected_protocol_sha256=PROTOCOL))
        except ValueError as stop:
            assert str(stop)=="owner-authorization"
        else:
            raise AssertionError("unauthorized E390")
    modules=load_inherited(args.replication_stage,args.e388_stage)
    frame=modules[0].load_frame()
    check_policy(modules,frame)
    check_rollups(modules,frame)
    print("E390 generated passed: exact frozen side assignment in both roles, common eight-card budget, "
          "subsecond cutoff and four abstention controls, paired project effects and owner-scope gate.")
