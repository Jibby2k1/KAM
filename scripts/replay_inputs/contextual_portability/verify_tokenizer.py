"""Verify exact GPT-2 vocabulary and merge equivalence on registered text."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from prepare_transfer import new_docs
from probe import sha, sources


def audit(base, context, regime, work):
    model=work/"gpt-neo"
    pinned=json.loads((model/"hub.json").read_text())
    assert pinned["sha"]=="21def0189f5705e2521767faed922f1f15e7d7db"
    names=("config.json","vocab.json","merges.txt","model.safetensors")
    contents={n:sha(model/n) for n in names}
    for n in pinned["siblings"]:
        f=n["rfilename"]
        if f not in names:
            continue
        path=model/f
        assert path.stat().st_size==n["size"]
        if "lfs" in n:
            assert contents[f]==n["lfs"]["sha256"]
        else:
            blob=hashlib.sha1(f"blob {n['size']}\0".encode()+path.read_bytes()).hexdigest()
            assert blob==n["blobId"]
    old=base/"subword-occurrence-write/model/tokenizer.json"
    model_data=json.loads(old.read_text())
    assert model_data["model"]["vocab"]==json.loads((model/"vocab.json").read_text())
    merges=[line for line in (model/"merges.txt").read_text().splitlines() if line.strip() and not line.startswith("#version")]
    assert merges==model_data["model"]["merges"]
    other=Tokenizer(BPE.from_file(str(model/"vocab.json"),str(model/"merges.txt")))
    other.pre_tokenizer=ByteLevel(add_prefix_space=False)
    current=Tokenizer.from_file(str(old))
    # The standard tokenizer pipeline uses native byte-level pretokenization,
    # preserving the one specially recognized document-end marker.
    other.add_special_tokens(["<|endoftext|>"])
    parent=regime/"transfer"
    roster=json.loads((parent/"roster.json").read_text())
    opened=json.loads((base/"common-pretrained-identity/held-source.json").read_text())
    count={}
    for label in ("dev","ecb","dubois","keller"):
        x=(sources(base,label,current,opened) if label=="dev" else new_docs(parent/"raw",current,roster,label))
        y=(sources(base,label,other,opened) if label=="dev" else new_docs(parent/"raw",other,roster,label))
        assert x.keys()==y.keys()
        for k in x:
            if not (len(x[k])==len(y[k]) and (x[k]==y[k]).all()):
                raise ValueError(f"encoded role changed in {label}/{k}")
        count[label]={"groups":len(x),"tokens":sum(map(len,x.values()))}
    return dict(revision=pinned["sha"],repo="EleutherAI/gpt-neo-125m",sha256=contents,
                original_tokenizer=sha(old),matching_vocabulary=len(model_data["model"]["vocab"]),
                matching_merges=len(merges),encoded_roles=count)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("context",type=Path)
    cli.add_argument("regime",type=Path)
    cli.add_argument("work",type=Path)
    a=cli.parse_args()
    (a.work/"tokenizer-parity.json").write_text(json.dumps(audit(a.base,a.context,a.regime,a.work),sort_keys=True,indent=2)+"\n")
