#!/usr/bin/env python3
"""Confine the source gate diagnosis to two authenticated Debian binary indexes."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import lzma
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GATE_SHA = "671d95f60f691e4bf680fdfb8db5ff2bf365d58935af2c5a7baf7e4e70e214ef"
FAILED_LOCK_SHA = "6280c1fb191c49a857c2e89a2dd4746b85006229138281b5c67bd3e78a8c19b1"
SOURCE_LOCK_SHA = "01cb01bca7539a746f42b5ab502e53ccade0060f019e4bfc652063c376756234"
CHECKED_FILES = (b"Architecture", b"Package", b"Source", b"Description", b"Section", b"Provides")
PROJECTIONS = ("normalized_synopsis","Package","Source","Section","unversioned_Provides","rendered_128_tokens")


def registered():
    spec=importlib.util.spec_from_file_location("registered_late_replication",ROOT/"replicate.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base,dense,lex,source=module.apis()
    assert lex.digest(ROOT/"gate-stop.json")==GATE_SHA
    assert lex.digest(ROOT/"run-lock.json")==FAILED_LOCK_SHA
    assert lex.digest(ROOT/"source-lock.json")==SOURCE_LOCK_SHA
    assert module.bind_source(source).verify_lock()==lex.read(ROOT/"source-lock.json")
    return base,lex,source


def full_projection(fields,base,roster):
    package=fields[b"Package"]
    source=roster.SOURCE.fullmatch(fields.get(b"Source",package))
    assert source is not None
    synopsis=tuple(roster.lexical_tokens(fields.get(b"Description",b"")))
    section=fields.get(b"Section",b"")
    names={name.strip() for name in fields.get(b"Provides",b"").split(b",")}
    bare=tuple(sorted(name for name in names if base.BARE.fullmatch(name)))
    additions=base.fields_for_row(fields,roster)
    profile=(*synopsis,*(token for field in additions for token in field))[:128]
    return synopsis,package,source.group(1),section,bare,profile


def alternate_parse(stanza):
    fields={}
    for line in stanza.splitlines():
        if line[:1] in (b" ",b"\t"):
            continue
        label,sep,value=line.partition(b":")
        if sep and label in CHECKED_FILES:
            assert label not in fields
            assert value.startswith((b" ",b"\t"))
            fields[label]=value[1:]
    return fields


def digest_map(rows,lex):
    safe_rows=[[package.decode("ascii"),[[value.decode("ascii") for value in entry] if i==4 else
               entry.decode("ascii") if isinstance(entry,bytes) else entry
               for i,entry in enumerate(fields)]] for package,fields in sorted(rows.items())]
    return sha256(lex.packed(safe_rows)).hexdigest()


def inspect_index(path,pin,base,lex,roster):
    assert path.stat().st_size==pin["bytes"] and lex.digest(path)==pin["sha256"]
    with lzma.open(path,"rb") as stream:
        compressed_image=stream.read()
    primary, replicate={},{}
    counts, multi, conflicts=Counter(),set(),set()
    for stanza in compressed_image.split(b"\n\n"):
        parsed=base.PACKAGES.findall(stanza)
        fields=dict(parsed)
        if fields.get(b"Architecture")!=b"amd64":
            continue
        assert len(fields)==len(parsed)
        second=alternate_parse(stanza)
        assert second==fields
        p=fields[b"Package"]
        value=full_projection(fields,base,roster)
        if p in primary:
            multi.add(p)
            counts["repeated_stanzas_beyond_first"]+=1
            disagree=[name for name,a,b in zip(PROJECTIONS,primary[p],value,strict=True) if a!=b]
            if disagree:
                conflicts.add(p)
                counts["repeated_stanzas_with_any_allowed_conflict"]+=1
                for name in disagree:
                    counts["conflicts_"+name]+=1
            else:
                counts["repeated_stanzas_identical_full_projection"]+=1
        counts["amd64_stanzas"]+=1
        primary.setdefault(p,value)
    for stanza in reversed(compressed_image.split(b"\n\n")):
        parsed=alternate_parse(stanza)
        if parsed.get(b"Architecture")==b"amd64":
            replicate.setdefault(parsed[b"Package"],full_projection(parsed,base,roster))
    assert set(primary)==set(replicate)
    independent_mismatch=sum(primary[name]!=replicate[name] for name in primary)
    if not conflicts:
        assert independent_mismatch==0
    return {
        "catalog_sha256":pin["sha256"],"amd64_stanzas":counts["amd64_stanzas"],
        "distinct_package_count":len(primary),"distinct_repeated_packages":len(multi),
        "repeated_stanzas_beyond_first":counts["repeated_stanzas_beyond_first"],
        "repeated_stanzas_identical_full_projection":counts["repeated_stanzas_identical_full_projection"],
        "repeated_stanzas_with_any_allowed_conflict":counts["repeated_stanzas_with_any_allowed_conflict"],
        "distinct_packages_with_allowed_conflict":len(conflicts),
        "conflicts_by_projection":{name:counts["conflicts_"+name] for name in PROJECTIONS},
        "first_last_projection_map_differences":independent_mismatch,
        "first_projection_map_sha256":digest_map(primary,lex),
        "last_projection_map_sha256":digest_map(replicate,lex),
    }


def main(output):
    base,lex,source=registered()
    roster=source.source_module()
    lock=lex.read(ROOT/"source-lock.json")
    checks=[]
    for asset in lock["assets"]:
        pin=asset["existing_binary_package_index"]
        checks.append(inspect_index(source.ARCHIVE/"indexes"/(pin["sha256"]+".xz"),pin,base,lex,roster))
    safe=all(item["distinct_packages_with_allowed_conflict"]==0 and item["first_last_projection_map_differences"]==0
             and item["first_projection_map_sha256"]==item["last_projection_map_sha256"] for item in checks)
    receipt={"protocol":"kam-ld06-debian-late-signed-allowed-projection-diagnosis-v1",
             "previous_gate_sha256":GATE_SHA,"source_lock_sha256":SOURCE_LOCK_SHA,
             "diagnostic_script_sha256":lex.digest(Path(__file__)),"source_only_catalog_count":len(checks),
             "no_ranks_or_targets_read":True,"authorized_identical_projection_merge":safe,
             "catalogs":checks}
    with output.open("x") as stream:
        stream.write(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"aggregate_sha256":lex.digest(output),"authorized_identical_projection_merge":safe,"catalogs":checks}))


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"source-gate-diagnosis.json")
    main(parser.parse_args().output)
