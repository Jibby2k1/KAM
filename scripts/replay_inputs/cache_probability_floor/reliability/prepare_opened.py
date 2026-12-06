"""Generate the registered +3 substitution on the prior opened tapes."""
import argparse
from pathlib import Path

from features import save_features
from native_count import raw, train
from native_tape import sha, write
from signed import read
from strong_features import wire


def build(record, native, signed, out):
    manifest = read(record/"features"/"opened-features.json")
    native_config = native/"run"/"count-fit.json"
    assert manifest["count"] == sha(native_config)
    source = signed/"tape"
    assert manifest["source"] == sha(source/"receipt.json")
    cfg=read(native_config)
    assert cfg["tape"]==sha(native/"tape"/"receipt.json")
    model=train(raw(native/"tape","train")[0])
    out.mkdir(mode=0o700,exist_ok=False)
    roles={}
    for cohort in ("wiki","crec"):
        x,b,g=wire(source,cohort)
        key=f"{cohort}-3"
        roles[key]=save_features(out,key,x,b,g,model,cfg,3)
    write(out/"augmented-features.json",dict(count=sha(native_config),source=manifest["source"],roles=roles))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("record","native","signed","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    build(a.record,a.native,a.signed,a.out)
