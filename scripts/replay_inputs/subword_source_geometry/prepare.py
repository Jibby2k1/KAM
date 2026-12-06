"""Create a disjoint, exact-audited, same-token-budget pretraining tape."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit

import numpy as np


WINDOW=1024
TARGETS=128
KEY=32
LIMIT={"train":8192,"validation":1024,"test":1024}
BUFFER={"train":8192,"validation":2048,"test":2048}


def sha_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**21),b""):
            h.update(b)
    return h.hexdigest()


def digest(text):
    return hashlib.blake2b(text.encode(),digest_size=16).digest()


def role(host):
    x=int.from_bytes(digest(host)[:4],"little") % 100
    return "train" if x<90 else "validation" if x<95 else "test"


def source_host(url):
    try:
        return (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def token_keys(t):
    windows=np.lib.stride_tricks.sliding_window_view(t,KEY)
    return tuple(z.tobytes() for z in windows[WINDOW-TARGETS-KEY:WINDOW-KEY])


def gather(file,tokenizer):
    import pyarrow.parquet as pp
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer))
    vocab=tok.get_vocab()
    assert max(vocab.values())<65536
    p=pp.ParquetFile(file)
    assert set(("url","dump","text"))<=set(p.schema_arrow.names)
    groups={key:[] for key in LIMIT}
    used=set()
    size=0
    rng=np.random.default_rng(340679)
    for index in rng.permutation(p.num_row_groups):
        for batch in p.iter_batches(batch_size=256,row_groups=[int(index)],columns=["url","dump","text"]):
            size += batch.num_rows
            d=batch.to_pydict()
            candidates=[]
            for url,snapshot,text in zip(d["url"],d["dump"],d["text"],strict=True):
                if not url or not text or len(text)<1200 or not snapshot:
                    continue
                host=source_host(url)
                if not host:
                    continue
                split=role(host)
                if len(groups[split])>=BUFFER[split]:
                    continue
                h=digest(text)
                if h in used:
                    continue
                candidates.append((split,host,str(snapshot),h,text))
            encoded=tok.encode_batch([x[-1] for x in candidates],add_special_tokens=False)
            for (split,host,date,h,_),e in zip(candidates,encoded,strict=True):
                if len(e.ids)<WINDOW or len(groups[split])>=BUFFER[split] or h in used:
                    continue
                start=int.from_bytes(h[:8],"little") % (len(e.ids)-WINDOW+1)
                row=np.asarray(e.ids[start:start+WINDOW],dtype="<u2")
                used.add(h)
                groups[split].append((digest(host).hex(),date,h.hex(),row))
            if all(len(v)==BUFFER[k] for k,v in groups.items()):
                return groups,size
    raise ValueError({k:len(v) for k,v in groups.items()})


def sanitize(groups,scanner):
    candidates={key for k in ("test","validation") for _,_,_,r in groups[k] for key in token_keys(r)}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        a,b,c=(p/key for key in ("queries","train","overlap"))
        a.write_bytes(b"".join(sorted(candidates)))
        b.write_bytes(b"".join(r.tobytes() for *_,r in groups["train"]))
        z=subprocess.run([scanner,a,b,c],check=True,text=True,capture_output=True)
        total,unique,shared=map(int,z.stdout.split())
        assert unique==len(candidates) and total==len(groups["train"])*(WINDOW-KEY+1)
        raw=c.read_bytes()
        assert len(raw)==shared*2*KEY
        reserved={raw[i:i+2*KEY] for i in range(0,len(raw),2*KEY)}
    receipt={"candidate_prefixes":len(candidates),"train_offsets":total,"train_overlap_prefixes":shared}
    selected={"train":groups["train"]}
    for key in ("test","validation"):
        ok=[]
        rejected=0
        for item in groups[key]:
            keys=token_keys(item[-1])
            if not reserved.isdisjoint(keys):
                rejected+=1
                continue
            ok.append(item)
            reserved.update(keys)
            if len(ok)==LIMIT[key]:
                break
        assert len(ok)==LIMIT[key],(key,len(ok),rejected)
        selected[key]=ok
        receipt[f"{key}_excluded_windows"]=rejected
    return selected,receipt


def write(out,rows,overlap,scanned,source):
    out.mkdir(mode=0o700,exist_ok=False)
    hosts=set()
    receipt={"rows_scanned":scanned,"overlap":overlap,"roles":{},
             "source":sha_file(source/"SOURCE_LOCK.json"),"tokenizer_bytes":sha_file(source/"tokenizer.json")}
    for role,items in rows.items():
        host,snapshot,doc,values=map(list,zip(*items,strict=True))
        partition=set(host)
        assert hosts.isdisjoint(partition)
        hosts.update(partition)
        path=out/f"{role}.npz"
        np.savez(path,tokens=np.stack(values),hosts=np.asarray(host),snapshots=np.asarray(snapshot),docs=np.asarray(doc))
        receipt["roles"][role]=dict(sha256=sha_file(path),documents=len(set(doc)),hosts=len(partition),
             windows=len(items),targets=len(items)*TARGETS,snapshots=[min(snapshot),max(snapshot)])
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","scanner","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    groups,census=gather(a.source/"corpus.parquet",a.source/"tokenizer.json")
    chosen,overlap=sanitize(groups,a.scanner.resolve())
    write(a.out,chosen,overlap,census,a.source)
