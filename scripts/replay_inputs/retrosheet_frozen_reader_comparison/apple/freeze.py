"""Bind reader IO, checkpoint identities and score code without revealing labels."""
from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import copyfile

from score import ARMS, HERE, SEEDS, SETS, digest, load, save

ADMISSION = "dd3cb98b5e185f4f0aa69b2cd44a1ba311fc22e4a25fd14d900cd94274a9a17e"


def prepare_panel(source, targets, metal_loader, cuda_loader):
    receipt=source/"reader-receipt.json"
    assert digest(receipt)==ADMISSION
    source_meta=load(receipt)
    assert source_meta["separate_prompt_and_truth_files"] and source_meta["no_model_outputs_opened"]
    assert source_meta["source_qualification_sha256"]==load(HERE/"protocol.json")["source_qualification_sha256"]
    check=load(HERE/"adapter-pins.json")
    assert set(check)=={f"{a}-{s}" for a in ARMS for s in SEEDS}
    file_hashes={}
    variant_views={"primary":16,"guard":24}
    for group in ("blind","truth"):
        files={}
        for name in SETS:
            relative=f"{group}/{name}.json"
            p=source/relative
            record=source_meta["files"][relative]
            assert p.stat().st_size==record["bytes"] and digest(p)==record["sha256"]
            files[name]=record["sha256"]
            if group=="blind":
                blind=load(p)
                assert len(blind)==20 and len({row["episode_id"] for row in blind})==20
                assert {r["season"] for r in blind}=={1980 if name.startswith("development") else 1983}
                expected=variant_views[name.split("-")[-1]]
                for episode in blind:
                    assert len(episode["views"])==expected
                    assert len({v["id"] for v in episode["views"]})==expected
                    assert all(v["alignment"] in (-1,1) and isinstance(v["prompt"],str) and v["prompt"]
                               for v in episode["views"])
        file_hashes[group]=files
    pinned={"protocol_sha256":digest(HERE/"protocol.json"),"score_sha256":digest(HERE/"score.py"),
            "grade_sha256":digest(HERE/"grade.py"),"reader_admission_sha256":ADMISSION,
            "loaders":{"metal":digest(metal_loader),"cuda":digest(cuda_loader)},"adapter_pins":check,**file_hashes}
    os.umask(0o077)
    for target in targets:
        target.mkdir(mode=0o700)
        for group in file_hashes:
            (target/group).mkdir(mode=0o700)
            for name in SETS:
                relative=f"{group}/{name}.json"
                copyfile(source/relative,target/relative)
        copyfile(receipt,target/"reader-receipt.json")
        save(target/"trial-lock.json",pinned)
    print({"devices":len(targets),"scored_seasons":2,"primary_per_season":320,"guard_per_season":480},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("source","metal-loader","cuda-loader"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--outputs",nargs="+",type=Path,required=True)
    a=p.parse_args()
    prepare_panel(a.source,a.outputs,a.metal_loader,a.cuda_loader)
