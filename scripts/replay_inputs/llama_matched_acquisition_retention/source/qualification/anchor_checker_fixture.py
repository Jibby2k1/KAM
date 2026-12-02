"""Generated acceptance and rejection for the custody-host read-only source audit."""
from argparse import Namespace
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import check_anchor_tapes as check
import finalize_source as finalize

PANEL_NAMES=("fit","new-dev","old-dev-wiki","old-dev-code","new-held","old-held-wiki","old-held-code")


def jsonfile(path,value):
    path.write_text(json.dumps(value,sort_keys=True)+"\n")
    return check.digest(path)


def fingerprint(text):
    return hashlib.sha256(check.normalized(text).encode()).hexdigest()


def prepare(root,case):
    fit,held,anchor=(root/x for x in ("fit","held","anchor"))
    for p in (fit,held,anchor):
        p.mkdir()
    (anchor/"corpus").mkdir()
    manifest={}
    example=np.arange(513,dtype="<u4")+1000
    for domain in check.ROLES:
        for split in check.SPLITS:
            key=f"{domain}-{split}"
            raw=anchor/"corpus"/(key+".bin")
            source=f" = Safe {domain} {split} = \nGenerated fixture source."
            raw.write_bytes(source.encode()+b"\n\x00\n")
            history=np.arange(2048,dtype="<u4")+100000
            if case=="token_collision" and key=="wiki-train":
                history[31:544]=example
            tape=anchor/(key+".u32")
            history.tofile(tape)
            manifest[key]={"tokens":len(history),"sha256":check.digest(tape),"source_sha256":check.digest(raw)}
    manifest_sha=jsonfile(anchor/"token-manifest.json",manifest)
    records={}
    for i,name in enumerate(PANEL_NAMES):
        side=held if "held" in name else fit
        file=side/(name+".npy")
        np.save(file,(example+i*1000).reshape(1,-1),allow_pickle=False)
        tag=side/(name+"-lineage.json")
        if name in ("old-held-wiki","old-held-code"):
            family="article:unused article" if "wiki" in name else "repo:never/held"
            if case=="family_collision" and "wiki" in name:
                family="article:safe wiki validation"
            line=[{"member_doc_family":family,"doc_normalized_sha256":fingerprint(f"unused {name}")}]
        else:
            line={"identity":{}}
        records[name]={"rows":1,"groups":1,"sha256":check.digest(file),"lineage_sha256":jsonfile(tag,line)}
    seal={"fit_and_held_physically_separate":True,"held_model_outcomes_opened":False,
          "exact_no_local_prior_window_collisions":True,"anchor_tape_audit_passed":False,
          "old_anchor_document_family_audit_passed":False,"old_group_capacity_passed":True,
          "source_phase":"local-source-locked-before-anchor-audit","panels":records}
    source_pin=jsonfile(fit/"data-seal.json",seal)
    assert jsonfile(held/"data-seal.json",seal)==source_pin
    map_file=root/"map.json"
    group_map={fingerprint(" = Safe code validation = \nGenerated fixture source."):["repo:safe/validation"]}
    map_sha=jsonfile(map_file,group_map)
    opts=Namespace(fit_source=fit,held_source=held,source_seal_sha=source_pin,pg=None,old=None,
        pg_sha=None,old_sha=None,anchor=anchor,anchor_sha=manifest_sha,code_archive_repo_projection=map_file,
        code_archive_repo_projection_sha=map_sha,output=root/"report.json")
    return opts


def run():
    original_manifest=check.EXPECTED_ANCHOR_MANIFEST
    observed=Counter()
    try:
        for case in ("clean","token_collision","family_collision"):
            with TemporaryDirectory() as d:
                base=Path(d)
                opts=prepare(base,case)
                check.EXPECTED_ANCHOR_MANIFEST=opts.anchor_sha
                check.main(opts)
                report=check.read(opts.output)
                assert report["anchor_tape_audit_passed"]==(case!="token_collision")
                assert report["old_anchor_document_family_audit_passed"]==(case!="family_collision")
                out=base/"admitted.json"
                fin=Namespace(preadmission=opts.fit_source/"data-seal.json",audit=opts.output,
                              expected_preseal=opts.source_seal_sha,expected_cpu_audit=check.digest(opts.output),output=out)
                try:
                    finalize.main(fin)
                except ValueError:
                    assert case!="clean" and not out.exists()
                else:
                    assert case=="clean" and check.read(out)["anchor_tape_audit_passed"] is True
                observed[case]+=1
    finally:
        check.EXPECTED_ANCHOR_MANIFEST=original_manifest
    assert len(observed)==3
    print("E176 generated clean source admission and token/family rejection passed.")


if __name__=="__main__":
    run()
