"""Prepare only exact blinds and two sealed rank factors for cache microbenchmarks."""
import hashlib
import json
import os
from pathlib import Path
from io import BytesIO

import numpy as np

BASE=Path("/blue/uf-dsi/rvalle1")
CASES=(
    {"name":"finqa-test","input":BASE/"kam_e431_finqa_test_20261202_v1/test",
     "parent":BASE/"kam_e424_finqa_rank_20261202_v1/selection-v1",
     "selection":"3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8",
     "encoder":"515f12d1dfa209e0ae816f7e657edc17ab30e8a3f7740be27565d64bfe9539d1",
     "tokens":"b25d8538b9cfb31d4bde5e3499f7a96fe8fc9de0322ba77973eb700745101f3c",
     "seed":424013,"out_notes":(1147,35862)},
    {"name":"contractnli-test","input":BASE/"kam_e430_contractnli_20261202_v1/official-test",
     "parent":BASE/"kam_e430_contractnli_20261202_v1/selection-v1",
     "selection":"c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247",
     "encoder":"097ed4afad93dcb346c7fd45a76a757d999d31884fe91824558722fc014c2791",
     "tokens":"fd09640e1358044269aebe1429f7a66a5fba8ddccf386026fd71657445283a11",
     "seed":430013,"out_notes":(128,11030)},
)


def verify(path, pin):
    data=path.read_bytes()
    if path.is_symlink() or hashlib.sha256(data).hexdigest()!=pin:
        raise ValueError("frozen cache benchmark source hash differs")
    return data


def write(file, bytes_):
    with os.fdopen(os.open(file,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),"wb") as stream:
        stream.write(bytes_)
    return hashlib.sha256(bytes_).hexdigest()


def pack(reg, output):
    parent=reg["parent"]
    base=reg["input"]
    source=json.loads(verify(parent/"selection.safe.json",reg["selection"]))
    encoder=json.loads(verify(base/"features-v1/encoding.safe.json",reg["encoder"]))
    token=json.loads(verify(base/"blind/token-receipt.safe.json",reg["tokens"]))
    assert reg["out_notes"]==(token["questions"],token["candidate_instances"])
    assert token["role"]==encoder["role"]=="official-test"
    assert encoder["source_receipt_sha256"]==reg["tokens"] and encoder["input_token_sha256"]==token["tokens_sha256"]
    assert encoder["native_ranked_or_any_labels_opened"] is False and token["gold_or_model_scores_opened"] is False
    state, = [x for x in source["checkpoints"] if x["arm"]=="true" and x["seed"]==reg["seed"]]
    assert state["filename"]==f'true-{reg["seed"]}.npz'
    state_pin=state.get("sha256",state.get("state_sha256"))
    with np.load(BytesIO(verify(parent/"checkpoints"/state["filename"],state_pin)),allow_pickle=False) as f:
        assert set(f.files)=={"u","v"}
        state={k:f[k] for k in f.files}
    with np.load(BytesIO(verify(base/"features-v1/features.private.npz",encoder["features_sha256"])),allow_pickle=False) as f:
        result={"query_vectors":f["query"],"key_vectors":f["passage"]}
    with np.load(BytesIO(verify(base/"blind/tokens.private.npz",token["tokens_sha256"])),allow_pickle=False) as c:
        keys={"query_reference":"qref","candidate_reference":"kref","candidate_kind":"kinds","candidate_indptr":"offsets"}
        result.update({new:c[old] for old,new in keys.items()})
    result.update(state)
    raw=BytesIO()
    np.savez(raw,**{key:np.ascontiguousarray(value) for key,value in result.items()})
    writer=output/reg["name"]
    writer.mkdir(mode=0o700)
    npz=write(writer/"benchmark.private.npz",raw.getvalue())
    safe={"study":"e432-native-fixed-ranker-cache-input-v1","role":reg["name"],
          "registered_seed":reg["seed"],"selection_receipt_sha256":reg["selection"],
          "checkpoint_sha256":state_pin,"token_receipt_sha256":reg["tokens"],
          "encoding_receipt_sha256":reg["encoder"],"features_sha256":encoder["features_sha256"],
          "owner_npz_sha256":npz,"questions":token["questions"],"candidate_instances":token["candidate_instances"],
          "rank_or_gold_opened":False}
    write(writer/"provenance.safe.json",(json.dumps(safe,sort_keys=True,separators=(",",":"))+"\n").encode())
    return reg["name"], npz


if __name__=="__main__":
    import sys
    out=Path(sys.argv[1]).resolve()
    out.mkdir(mode=0o700)
    print(json.dumps(dict(pack(reg,out) for reg in CASES),sort_keys=True))
