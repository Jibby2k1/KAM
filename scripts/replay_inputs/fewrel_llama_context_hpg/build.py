"""Freeze author-controlled canaries and the prior disjoint natural prompt panel for HPG."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "fewrel_role_source"
LARGER = ROOT / "smollm3_model_preflight"
CONTROL = LARGER / "context_control" / "context_control.py"
source = ROOT.parent / "fewrel_role_reader" / "primary-v1"
context = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("prior_context_control",CONTROL))
spec.loader.exec_module(context)
native, repair = context.native, context.repair


def record(prompt, sign):
    return {"prompt":prompt,"alignment":int(sign)}


def main(out):
    choice_groups = repair.synthetic(ROOT / "pid2name.json")
    assert len(choice_groups) == 10
    generated, generated_gold = {},[]
    for chapter in choice_groups.values():
        generated_gold.append([example["true_earlier"] for example in chapter["examples"]])
    assert all(sorted(pair)==[-1,1] for pair in generated_gold)
    for arm in repair.ARMS:
        generated[arm]=[[[record(*repair.edit_prompt(row,arm)) for row in example["views"]]
                            for example in chapter["examples"]] for chapter in choice_groups.values()]
    prior = CONTROL.parent / "sealed-v1"
    protocol = context.verify_software()
    prior_seal = native.load(prior / "input-seal.json")
    assert native.digest(prior / "blind.json")==prior_seal["blind_sha256"]
    original = native.load(prior / "blind.json")
    from collections import defaultdict
    natural, truth = {},{}
    labels = context.source_paths(source,protocol)
    for family in protocol["families"]:
        entries=original[family]
        wanted={v["id"] for pair in entries for group in pair["groups"] for v in group}
        by_id={r["id"]:r for r in native.rows(labels[family][0]) if r["id"] in wanted}
        assert len(by_id)==len(wanted)==24*8
        store = []
        for pair in entries:
            pair_labels=[]
            for group in pair["groups"]:
                targets,={1 if by_id[row["id"]]["head_first"] else -1 for row in group}
                assert all(by_id[row["id"]]["pair_id"]==pair["pair"] for row in group)
                pair_labels.append(targets)
                for arm in context.ARMS:
                    for row in group:
                        _,_,alignment,_=context.rendered(row,arm)
                        assert alignment*targets==1-2*by_id[row["id"]]["gold_slot"]
            assert sorted(pair_labels)==[-1,1]
            store.append(pair_labels)
        truth[family]=store
        family_arms={}
        for arm in context.ARMS:
            packets=[]
            for pair in entries:
                pages=[]
                for group in pair["groups"]:
                    prepared=[context.rendered(row,arm) for row in group]
                    pages.append([record(prompt, direction) for _,prompt,direction,_ in prepared])
                packets.append(pages)
            family_arms[arm]=packets
        natural[family]=family_arms
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    data={"generated-reader.json":generated,"generated-gold.json":generated_gold,
          "private-natural-reader.json":natural,"private-natural-gold.json":truth}
    for file,body in data.items():
        native.write(out / file,body)
        (out / file).chmod(0o600)
    native.write(out / "input-seal.json",{"code_sha256":native.digest(Path(__file__)),
        "prior_context_seal_sha256":native.digest(prior / "input-seal.json"),
        "context_experiment_code_sha256":native.digest(CONTROL),
        "files_sha256":{file:native.digest(out / file) for file in data},
        "generated_pairs":10,"natural_pairs_by_family":{f:len(v) for f,v in truth.items()},
        "label_fields_present_in_reader":False})
    print("Sealed 10 generated and 72 held-out pairs. Labels in separate file.",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
