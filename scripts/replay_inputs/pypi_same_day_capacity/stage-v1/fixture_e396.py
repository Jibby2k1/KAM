"""Generated capacity/independence checks with a native-shaped file ledger."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from capacity_e396 import K, add_project, classify_steps, empty_panel, exact_witness, gate, pair_roles, reserved_neighborhood
from replay_e396 import PROTOCOL, execute, load_e390, public_inputs


def sample(name, p, method):
    base = p.utc_us("2021-06-01T00:00:00Z")
    versions = [f"4.0.{i}" for i in range(12)]
    requires = [7,8,8,8,8,9,9,9,9,9,9,9]
    files=[]
    for idx,(release, req) in enumerate(zip(versions,requires,strict=True)):
        for extension, microseconds in (("py3-none-any.whl",0),("tar.gz",5_000_000)):
            postfix = ("-" if extension.endswith(".whl") else ".") + extension
            files.append({
                "filename":f"{name}-{release}{postfix}",
                "upload-time":method.utc(base+idx*600_000_000+microseconds+60_000_000),
                "size":1,"hashes":{},"url":"https://example.invalid/generated",
                "yanked":False,"requires-python":f">=3.{req}",
            })
    return {"name":name, "meta":{"api-version":"1.4","_last-serial":1},
            "versions":versions,"files":files},base


def rebuild(doc,name,frame,modules):
    p,prefix,_,_,capture=modules
    rows,_=p.project(p.canonical(doc),name,frame)
    owner=capture.private_project(doc,name,rows,frame)
    return prefix.rebuild(name,owner,frame)


def tests(modules, method, frame):
    p,_,_,_,_=modules
    role=frame["roles"]["commissioning"]
    name=role["projects"][0]["name"]
    doc, base=sample(name,p,method)
    files, states=rebuild(doc,name,frame,modules)
    candidates,_=p.qualify(states,role,frame)
    steps=classify_steps(states,files,candidates,p)
    day=base//p.DAY
    assert all(s.day==day and s.witness=="ordered-four-native-file-clocks" for s in steps)
    assert Counter(s.side for s in steps)=={"changed":2,"stable":9}
    assert len({s.opened for s in steps}) == 11

    occupancy=Counter({day:len(states)})
    pairs, stopped=pair_roles(name,steps,occupancy,"crowded-witnessed",frame,p)
    assert not stopped and len(pairs)==2
    assert all(a.day==b.day and a.versions.isdisjoint(b.versions) for a,b in pairs)
    assert len(set().union(*(step.versions for pair in pairs for step in pair)))==8
    assert pair_roles(name,steps,Counter({day:K}),"crowded-witnessed",frame,p) == ((),False)
    assert pair_roles(name,steps,Counter({day:K}),"witnessed",frame,p)[0]==pairs

    query = states[1].opened - 1
    before, after = p.at(states,query)[1],p.at(states,query+1)[1]
    assert before not in states[1:] and after == states[1] and before.literal!=after.literal
    assert before.opened//p.DAY==after.opened//p.DAY==query//p.DAY
    toy_calendar_candidates = states[1:1+K]
    assert len(toy_calendar_candidates)==K and all(s.opened//p.DAY == query//p.DAY for s in toy_calendar_candidates)
    assert p.at(toy_calendar_candidates,query)[0]=="no-retained-support"
    assert p.at(states[:K],query)[1] == before

    denied, denied_days = reserved_neighborhood(states,method.assignments(name,candidates,frame,p),p)
    assert denied_days=={day} and denied=={str(s.version) for s in states}
    assert [s for s in steps if s.day not in denied_days and not (s.versions&denied)]==[]
    no_reserved_files = {}
    excluded = classify_steps(states,no_reserved_files,candidates,p,denied,denied_days)
    assert all(s.witness=="E390-neighborhood-reserved" for s in excluded)
    panel=empty_panel()
    add_project(panel,name,role["projects"][0]["stratum"],candidates,steps,steps,occupancy,(day,day+1),frame,p)
    assert panel["project_days_active_cards_above_eight"]==1
    assert panel["pair_frontiers"]["crowded-witnessed"]["pairs"]==2
    assert not gate(panel["pair_frontiers"]["crowded-witnessed"])
    assert gate({"pairs":6,"projects":4,"strata":{0:3,1:3},"years":{0:3,1:3}})
    assert not gate({"pairs":6,"projects":3,"strata":{0:3,1:3},"years":{0:3,1:3}})

    def changed(field,value=None,delete=False):
        changed=deepcopy(doc)
        if delete:
            del changed["files"][1]
        else:
            changed["files"][1][field]=value
        return rebuild(changed,name,frame,modules)

    typed, ordered = changed("filename",delete=True)
    assert exact_witness(typed,ordered[0],ordered[1],day,p)=="missing-wheel-or-sdist"
    typed, ordered = changed("upload-time",method.utc(states[0].opened))
    assert exact_witness(typed,ordered[0],ordered[1],day,p)=="tied-file-class-openings"
    typed, ordered = changed("upload-time",method.utc(states[1].opened+10_000_000))
    assert exact_witness(typed,ordered[0],ordered[1],day,p)=="crossed-file-class-order"
    typed, ordered = changed("upload-time",method.utc(states[1].opened+p.DAY))
    assert exact_witness(typed,ordered[0],ordered[1],day,p)=="file-class-openings-off-day"


if __name__=="__main__":
    parser=ArgumentParser()
    for field in ("e390-stage","replication-stage","e388-stage"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    source=public_inputs()
    assert source["candidate_budget"]==8
    parent, method=load_e390(args.e390_stage)
    modules=parent.load_inherited(args.replication_stage,args.e388_stage)
    tests(modules,method,modules[0].load_frame())
    with patch("replay_e396.load_e390",side_effect=AssertionError("private ingress")):
        try:
            execute(SimpleNamespace(authorize="no",expected_protocol_sha256=PROTOCOL))
        except ValueError as failure:
            assert str(failure)=="owner-authorization"
        else:
            raise AssertionError("unauthorized audit")
    print("E396 generated passed: four distinct native-shaped file clocks, reserved neighborhoods, "
          "source floors, real within-day order and arbitrary calendar eight-card omission.")
