"""Verify exact cutoff and transport custody on generated replica metadata."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path

import confirm_e388 as e388


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    args=parser.parse_args()
    inherited,prefix,p,capture=e388.imported(args.source)
    from fixture_e387 import wire_for
    from fixture_physical_e383 import Clock, sample

    frame=p.load_frame()
    roster=frame["roles"]["replication"]["projects"]
    opted=roster[-1]["path"]
    docs={m["path"]:json.loads(sample(m["name"],2023+i%2)) for i,m in enumerate(roster)}

    def at(path, given_frame, deadline):
        if path==opted:
            raise p.SourceStop("body-cap")
        return wire_for(path,docs[path],inherited.transport_allowlist(given_frame))

    clock=Clock()
    original, owner=inherited.run_replication(frame,at,b"r"*32,e388.COMMISSIONING_CONFIRMATION,
                                              tick=clock.tick,wait=clock.wait)
    original.update(capture_started_utc="2026-12-02T00:01:10Z",capture_ended_utc="2026-12-02T00:01:20Z")
    original_raw=p.canonical(original)+b"\n"
    original_pin=p.sha(original_raw)
    audit,sources=e388.baseline(inherited,prefix,p,original_raw,owner,frame,expected=original_pin)
    assert audit["capacity"]["provisional-pass"] and len(sources)==9

    def run(reader):
        worker=Clock()
        return e388.confirm(prefix,p,capture,frame,audit,sources,reader,b"p"*32,tick=worker.tick,wait=worker.wait)

    seen=[]

    def refreshed(path, given_frame, deadline):
        seen.append(path)
        return at(path,given_frame,deadline)

    clean,local=run(refreshed)
    assert seen==[member["path"] for member in roster[:-1]]
    assert clean["decision"]=="confirmed" and clean["capacity"]==json.loads(p.canonical(original["capacity"]))
    assert local["before"]==local["after"] and clean["raw_bodies_or_artifacts_retained"] is False

    def revised(path,given_frame,deadline):
        if path!=roster[0]["path"]:
            return at(path,given_frame,deadline)
        doc=deepcopy(docs[path])
        doc["files"][1]["requires-python"]=">=3.12"
        return wire_for(path,doc,inherited.transport_allowlist(given_frame))

    changed,_=run(revised)
    assert changed["decision"]=="confirmation-stopped" and changed["equal_prefix_projects"]==8
    denied=deepcopy(owner)
    denied["typed"].pop(roster[0]["name"])
    try:
        e388.baseline(inherited,prefix,p,original_raw,denied,frame,expected=original_pin)
    except p.SourceStop:
        pass
    else:
        raise RuntimeError("tampered first independent round passed")
    print("E388 generated source authentication, nine original paths, exact capacity and mutation stop passed.")


if __name__=="__main__":
    main()
