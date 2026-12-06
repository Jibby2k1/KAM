"""Freeze a temporal role from the prescribed GovInfo issues."""
import argparse
from datetime import date, datetime
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from xml.etree import ElementTree as ET

import numpy as np
from tokenizers import Tokenizer

from prepare import KEY,TARGETS,WINDOW,sha_file,token_keys
from readout import write
from bank import build


BODY={"RULES","PRORULES","NOTICES","NEWPART","PRESDOC","PRESDOCS"}
BLOCK={"P","HD","FP","LI","SUBJECT"}


def paragraphs(e):
    if e.tag in {"PRTPAGE","CNTNTS"}:
        return
    if e.tag in BLOCK and not any(n.tag in BLOCK for n in e.iter() if n is not e):
        if text:="".join(e.itertext()).strip():
            yield text
        return
    for child in e:
        yield from paragraphs(child)


def body(path,issue):
    root=ET.parse(path).getroot()
    assert root.tag=="FEDREG"
    days={datetime.strptime(t.text.strip(),"%A, %B %d, %Y").date() for t in root.findall("DATE")}
    assert days=={date.fromisoformat(issue)}
    rows=[p for e in root if e.tag in BODY for p in paragraphs(e)]
    assert len(rows)>=300
    text=unicodedata.normalize("NFC","\n\n".join(rows)).replace("\u00ad","")
    text=re.sub(r"[^\S\n]+"," ",text)
    return re.sub(r"\n{3,}","\n\n",re.sub(r" *\n *","\n",text)).strip(),len(rows)


def run(prior, predecessor, learned, study, out):
    files=[p for d in (prior/"tape",prior/"transfer_tape",study/"fresh_tape") for p in sorted(d.glob("*.npz"))]
    files += [predecessor/"fresh_tape"/"fresh.npz",predecessor/"temporal"/"fresh_tape"/"fresh.npz"]
    files += [learned/"fresh_tape"/"fresh.npz", learned/"temporal"/"fresh_tape"/"fresh.npz"]
    roster=(out/"ISSUES.txt").read_text().splitlines()
    assert len(roster)==8 and len(set(roster))==8
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    rng=np.random.default_rng(620327)
    proposed={}
    source={}
    for issue in roster:
        path=out/"raw"/f"{issue}.xml"
        text,n=body(path,issue)
        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype="<u2")
        offsets=np.arange(0,len(ids)-WINDOW+1,TARGETS)
        proposed[issue]=[ids[i:i+WINDOW] for i in rng.permutation(offsets)[:320]]
        source[issue]=dict(source=f"https://www.govinfo.gov/bulkdata/FR/2026/{issue[5:7]}/FR-{issue}.xml",
                           sha256=sha_file(path),bytes=path.stat().st_size,paragraphs=n)
    query={k for rows in proposed.values() for row in rows for k in token_keys(row)}
    with TemporaryDirectory() as work:
        a,b,c=[Path(work)/x for x in ("queries","old_tapes","overlap")]
        a.write_bytes(b"".join(sorted(query)))
        with b.open("wb") as out_stream:
            for path in files:
                with np.load(path,allow_pickle=False) as z:
                    out_stream.write(z["tokens"].astype("<u2",copy=False).tobytes())
        offsets,unique,overlaps=map(int,subprocess.run([prior/"exact_audit",a,b,c],check=True,
                                                    text=True,capture_output=True).stdout.split())
        raw=c.read_bytes()
        assert len(raw)==overlaps*2*KEY and unique==len(query)
        blocked={raw[i:i+2*KEY] for i in range(0,len(raw),2*KEY)}
    group=[]
    windows=[]
    for issue,rows in proposed.items():
        accepted=0
        excluded=0
        for row in rows:
            keys=token_keys(row)
            if not blocked.isdisjoint(keys):
                excluded+=1
                continue
            accepted+=1
            blocked.update(keys)
            windows.append(row)
            group.append(issue)
            if accepted==64:
                break
        assert accepted==64,(issue,accepted)
        source[issue].update(windows=accepted,rejected=excluded)
    output=out/"fresh_tape"
    output.mkdir()
    path=output/"fresh.npz"
    np.savez(path,tokens=np.stack(windows),hosts=group)
    write(output/"receipt.json",dict(roles={"fresh":dict(sha256=sha_file(path),groups=len(roster),
          targets=len(windows)*TARGETS,windows=len(windows))},source=source,overlap=overlaps,offsets=offsets,
          roster=sha_file(out/"ISSUES.txt"), earlier={str(p):sha_file(p) for p in files}))
    build(output,out/"fresh_bank")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","predecessor","learned","study","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.prior,a.predecessor,a.learned,a.study,a.output)
