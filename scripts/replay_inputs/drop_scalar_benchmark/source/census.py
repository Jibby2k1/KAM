"""Count publisher-dev scalar eligibility only, without selecting any scored items."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from zipfile import ZipFile

SCALAR=re.compile(r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
PREFIX=re.compile(r"[a-zA-Z]+")


def scalar(row):
    gold=row.get("answer",{})
    txt=gold.get("number")
    return (isinstance(txt,str) and SCALAR.fullmatch(txt.strip()) is not None
            and not gold.get("spans") and not any(gold.get("date",{}).values()))


def domain_of(key):
    m=PREFIX.match(key)
    label=m[0].casefold() if m else "other"
    return {"nfl":"nfl","history":"history"}.get(label,"other")


def census(rows,components):
    candidates, item_domain = Counter(), Counter()
    options, disagreement = Counter(), 0
    for component in components:
        table=[(domain_of(key),q) for key in component for q in rows[key]["qa_pairs"] if scalar(q)]
        if not table:
            continue
        domains={d for d,_ in table}
        candidates[next(iter(domains)) if len(domains)==1 else "mixed"]+=1
        for domain,row in table:
            item_domain[domain]+=1
            options["questions"]+=1
            alternatives=row.get("validated_answers",[])
            if alternatives:
                options["has_alternate_annotations"]+=1
            disagreement+=any(a.get("number","").strip()!=row["answer"]["number"].strip() for a in alternatives
                               if isinstance(a.get("number",""),str))
    return {"eligible_components":sum(candidates.values()),"components_by_opaque_publisher_prefix":dict(candidates),
            "eligible_items":dict(options),"eligible_items_by_opaque_publisher_prefix":dict(item_domain),
            "eligible_items_with_a_nonidentical_alternate_number_field":disagreement,
            "source_components":len(components)}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--narrow-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    ns=p.parse_args()
    root=ns.narrow_root
    path=root/"scout.py"
    spec=importlib.util.spec_from_file_location("narrow_drop_scout",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.read(root/"execution-lock.json")=={n:mod.digest(root/n) for n in ("protocol.json","scout.py")}
    plan=mod.read(root/"protocol.json")
    info=plan["official_archive"]
    archive=root/"official-drop.zip"
    assert archive.stat().st_size==info["bytes"] and mod.digest(archive)==info["sha256"]
    with ZipFile(archive) as z, z.open(info["member"]) as f:
        raw=json.load(f)
    groups,meta=mod.qualify_components(raw)
    salt=plan["components"]["hash_salt"]
    previous=sorted(groups,key=lambda g:(mod.key(salt,"source-component","\0".join(sorted(g))),sorted(g)))
    outside=previous[plan["components"]["roster_component_max"]:]
    out={"count_scope":"publisher labelled dev only, native numeric field, source capacity only",
         "all_publisher_dev":census(raw,groups),"outside_earlier_256_component_scout":census(raw,outside),
         "passage_records":len(raw),"deduplication_receipt":meta,
         "timing_or_score_sample_selected":False,"raw_rows_exported":0,"hidden_test_opened":False,
         "model_runs":0,"source_archive_sha256":info["sha256"],
         "previous_code_lock_sha256":mod.digest(root/"execution-lock.json"),
         "own_census_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    with ns.output.open("x") as f:
        json.dump(out,f,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
