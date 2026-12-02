"""Build label-blind frozen E5 embeddings from authenticated token arrays."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "E5_LOCK.json").read_bytes())
LONG_POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
BUCKETS = (24,32,48,64,96,128,192,256,384,512)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f,"sha256").hexdigest()


def chunks_for(ids):
    if len(ids) <= LOCK["capacity"]:
        return [(ids, max(1,len(ids)-4))]
    outer, end = ids[:3], ids[-1:]
    body = ids[3:-1]
    parts = [body[i:i+508] for i in range(0,len(body),508)]
    require(sum(map(len,parts)) == len(body), "an overlength sequence lost a token")
    return [(np.concatenate((outer,part,end)),len(part)) for part in parts]


def read_sequences(raw, role, receipt, prefix):
    tokens = raw[role+"_tokens"]
    indptr = raw[role+"_sequence_indptr"]
    total = receipt["query_unique_token_total" if role=="query" else "passage_unique_token_total"]
    n = receipt["unique_query_tokens" if role=="query" else "unique_passage_tokens"]
    require(indptr.dtype == np.int64 and tokens.dtype == np.int32 and indptr.shape == (n+1,) and
            tokens.ndim==1 and len(tokens)==total and indptr[0]==0 and
            indptr[-1]==len(tokens) and ((indptr[1:]-indptr[:-1])>=4).all() and
            ((tokens>0)&(tokens<30522)).all(), "ragged token geometry differs")
    groups = [tokens[lo:hi] for lo,hi in zip(indptr[:-1],indptr[1:],strict=True)]
    require(all(ids[0]==101 and ids[-1]==102 and tuple(ids[1:3])==prefix for ids in groups),
            "frozen role prefix or sequence boundary differs")
    return groups


def read_role(path, pin, tokens_path, prefixes):
    require(digest(path)==pin, "token receipt pin differs")
    receive=json.loads(path.read_bytes())
    require(receive["encoder_revision"]==LOCK["revision"] and receive["no_truncation"]
            and not receive["gold_or_model_scores_opened"] and receive["long_input_policy_sha256"]==LONG_POLICY
            and receive["tokenizer_sha256"]==LOCK["files"]["tokenizer.json"]
            and digest(tokens_path)==receive["tokens_sha256"],"encoder role token pins differ")
    with np.load(tokens_path,allow_pickle=False) as raw:
        require(set(raw.files)=={"query_sequence_indptr","query_tokens","query_reference",
                "candidate_sequence_indptr","candidate_tokens","candidate_reference",
                "candidate_kind","candidate_indptr"},"unexpected fields in blind encoder wire")
        query = read_sequences(raw,"query",receive,prefixes["query"])
        passage = read_sequences(raw,"candidate",receive,prefixes["passage"])
        qref,kref,types,idx = (raw[k] for k in ("query_reference","candidate_reference",
                            "candidate_kind","candidate_indptr"))
        require(qref.dtype==kref.dtype==np.int32 and types.dtype==np.uint8 and idx.dtype==np.int64
                and qref.shape==(receive["questions"],) and kref.shape==(receive["candidate_instances"],)
                and types.shape==kref.shape and idx.shape==(len(qref)+1,) and idx[0]==0 and
                idx[-1]==len(kref) and (np.diff(idx)>0).all()
                and ((0<=qref)&(qref<len(query))).all() and ((0<=kref)&(kref<len(passage))).all() and
                (types<=1).all() and int(types.sum())==receive["table_rows"],
                "exact original candidate occurrence mapping differs")
        require(sum(len(p)>512 for p in passage)==receive["long_passage_sequences"] and
                sum(len(p)>512 for p in query)==receive["long_query_sequences"],"long census differs")
    return query,passage,receive


class FrozenEncoder:
    def __init__(self, model, device):
        self.model=model
        self.device=device

    @torch.inference_mode()
    def forward(self, sequences, width):
        ids = np.zeros((len(sequences),width),dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, seq in enumerate(sequences):
            ids[i,:len(seq)] = seq
            mask[i,:len(seq)] = 1
        x = torch.from_numpy(ids).to(self.device)
        a = torch.from_numpy(mask).to(self.device)
        features = self.model(input_ids=x,attention_mask=a,return_dict=True).last_hidden_state.float()
        sums = (features * a.unsqueeze(-1)).sum(dim=1)
        means = sums / a.sum(dim=1,keepdim=True)
        return means.cpu().numpy()

    def canary(self, prefix):
        x = np.array([101,*prefix,1996,4937,3231,102],np.int32)
        y = np.array([101,*prefix,2054,2003,2023,102],np.int32)
        first = self.forward([x,x,y],24)
        second=self.forward([x,x,y],24)
        wide=self.forward([x,x,y],64)
        require(np.isfinite(first).all() and np.array_equal(first,second) and np.array_equal(first[0],first[1])
                and np.max(abs(first-wide))<=3e-5 and np.max(abs(first[0]-first[2]))>1e-5,
                "generated E5 repeat, pad or distinction gate failed")
        return {"same_shape_repeat_exact":True,"duplicate_exact":True,
                "padding_max_abs":float(np.max(abs(first-wide))),"different_input_delta":float(np.max(abs(first[0]-first[2])))}

    def encode(self, sequences):
        n = len(sequences)
        summed = np.zeros((n,LOCK["dimension"]),dtype=np.float64)
        sums = np.zeros(n,dtype=np.float64)
        routes = defaultdict(list)
        for i,seq in enumerate(sequences):
            for chunk,w in chunks_for(seq):
                width = next(b for b in BUCKETS if len(chunk)<=b)
                routes[width].append((i,chunk,w))
        physical_slots=forward_calls=real_tokens=0
        begin=perf_counter()
        for width,pack in sorted(routes.items()):
            size=max(1,min(96,16384//width))
            for at in range(0,len(pack),size):
                group=pack[at:at+size]
                means=self.forward([p[1] for p in group],width)
                require(means.shape==(len(group),LOCK["dimension"]) and np.isfinite(means).all(),
                        "frozen E5 outputs differ in shape or finiteness")
                for (i,seq,w),v in zip(group,means,strict=True):
                    summed[i]+=w*v.astype(np.float64)
                    sums[i]+=w
                    real_tokens+=len(seq)
                physical_slots+=len(group)*width
                forward_calls+=1
        means=summed/sums[:,None]
        result=(means/np.linalg.norm(means,axis=1,keepdims=True)).astype(np.float32)
        require(np.isfinite(result).all() and np.max(abs(np.linalg.norm(result,axis=1)-1))<2e-6,
                "frozen E5 vector normalization gate failed")
        return result,{"encode_wall_s":perf_counter()-begin,"logical_sequences":n,
                       "physical_chunks":sum(map(len,routes.values())),
                       "real_tokens":real_tokens,"padded_token_slots":physical_slots,"forward_calls":forward_calls}


def main(args):
    require(not args.output.exists(),"fresh owner-only feature folder required")
    require(digest(ROOT/"LONG_INPUT_POLICY.md")==LONG_POLICY,"frozen chunking policy differs")
    start=perf_counter()
    for file, pin in LOCK["files"].items():
        require(digest(args.assets/file)==pin,"pinned E5 asset differs")
    tokenizer=Tokenizer.from_file(str(args.assets/"tokenizer.json"))
    prefixes={role:tuple(tokenizer.encode(role+": ",add_special_tokens=False).ids) for role in ("query","passage")}
    require(all(len(v)==2 for v in prefixes.values()),"pinned E5 role prefix changed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device(args.device)
    model=AutoModel.from_pretrained(args.assets,local_files_only=True,trust_remote_code=False,
                                    use_safetensors=True,torch_dtype=torch.float32)
    model.eval().requires_grad_(False).to(device)
    require(model.config.hidden_size==LOCK["dimension"] and model.config.max_position_embeddings==512,
            "physical E5 model geometry differs")
    encoder=FrozenEncoder(model,device)
    canary=encoder.canary(prefixes["passage"])
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    query,passage,receipt=read_role(args.receipt,args.receipt_sha256,args.tokens,prefixes)
    q,qclock=encoder.encode(query)
    k,kclock=encoder.encode(passage)
    args.output.mkdir(mode=0o700)
    arrays=args.output/"features.private.npz"
    with os.fdopen(os.open(arrays,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as stream:
        np.savez(stream,query=q,passage=k)
    result={"study":"kam-finqa-frozen-e5-encoded-e419-v2","role":receipt["role"],
            "source_receipt_sha256":args.receipt_sha256,"encoder_revision":LOCK["revision"],
            "input_token_sha256":receipt["tokens_sha256"],"features_sha256":digest(arrays),
            "cuda_device":torch.cuda.get_device_name() if device.type=="cuda" else None,
            "torch_version":str(torch.__version__),"dtype":"FP32","dimension":LOCK["dimension"],"canary":canary,
            "query":qclock,"passage":kclock,"native_ranked_or_any_labels_opened":False,
            "max_vram_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
            "application_wall_s":perf_counter()-start}
    path=args.output/"encoding.safe.json"
    path.write_text(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n")
    print(digest(path))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("assets","tokens","receipt","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--receipt-sha256",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    main(parser.parse_args())
