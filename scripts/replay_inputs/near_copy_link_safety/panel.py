"""Build fixed document-origin triplets and same-period candidate edges."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from features import document, normalized

ROOT=Path(__file__).resolve().parent
DATE=re.compile(r"-([A-Z][a-z]{2})-(\d{2})-(\d{4})(?:-|\.)")
CANDIDATES=80
EDGES=8


def key(*parts):
    return sha256((":".join(map(str,parts))).encode()).digest()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def train_input(path):
    texts=[]
    lookup={}
    categories={}
    both_conflict=set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024,columns=["Text 1","Text 2","Label","split"]):
        for row in batch.to_pylist():
            assert row["split"]=="train" and row["Label"] in ("same","different")
            a,b=(normalized(row[k]) for k in ("Text 1","Text 2"))
            if min(len(a),len(b))<40:
                continue
            for value in (a,b):
                if value not in lookup:
                    lookup[value]=len(texts)
                    texts.append(value)
            pair=tuple(sorted((lookup[a],lookup[b])))
            target=int(row["Label"]=="same")
            if pair in categories and categories[pair]!=target:
                both_conflict.add(pair)
            categories[pair]=target
    pairs=[p for p in categories if p not in both_conflict]
    labels=np.array([categories[p] for p in pairs],dtype=np.int8)
    return texts,pairs,labels,len(both_conflict)


def evaluation(path,train,other_period_texts=None):
    cols=["idx","cluster","duplicates","image_file_name","image_path","article","id"]
    in_rows=pq.read_table(path,columns=cols).to_pylist()
    lookup={r["idx"]:r for r in in_rows}
    assert len(lookup)==len(in_rows) and len({r["id"] for r in in_rows})==len(in_rows)
    rows=[]
    for r in in_rows:
        for dup in r["duplicates"]:
            assert lookup[dup]["cluster"]==r["cluster"]
        text=normalized(r["article"])
        match=DATE.search(r["image_path"])
        assert match
        date="-".join(match.groups())
        period=match.group(3)
        if len(text)<40 or text in train or (other_period_texts and text in other_period_texts):
            continue
        rows.append(dict(text=text,page=r["image_file_name"],source=r["cluster"],
                         idx=r["idx"],period=period,date=date))
    origins=defaultdict(set)
    for x in rows:
        origins[x["source"]].add(x["period"])
    assert max(map(len,origins.values()))==1,"cluster crosses period boundary"
    return rows,dict(raw=len(in_rows),kept=len(rows), dates=dict(Counter(r["date"] for r in rows)))


def vectorizer(texts):
    return TfidfVectorizer(analyzer="char",ngram_range=(3,4),max_features=36_000,min_df=4,
                           sublinear_tf=True,lowercase=False,dtype=np.float32).fit([t[:3000] for t in texts])


def nearest(matrix,periods):
    result=[None]*len(periods)
    edges=set()
    for period in sorted(set(periods)):
        idx=np.flatnonzero(np.asarray(periods)==period)
        sub=matrix[idx]
        for start in range(0,len(idx),40):
            scores=(sub[start:start+40]@sub.T).toarray()
            for i,row in enumerate(scores):
                pos=start+i
                row[pos]=-1
                count=min(CANDIDATES,len(row)-1)
                take=np.argpartition(-row,count-1)[:count]
                take=take[np.lexsort((idx[take],-row[take]))]
                anchor=int(idx[pos])
                result[anchor]=[(int(idx[j]),float(row[j])) for j in take if row[j]>0]
                edges.update(tuple(sorted((anchor,j))) for j,_ in result[anchor][:EDGES])
    return result,sorted(edges)


def panels(rows,matrix,neighbors):
    clusters=defaultdict(list)
    for i,r in enumerate(rows):
        clusters[r["source"]].append(i)
    taken=set()
    cases=[]
    for family, members in sorted(clusters.items(),key=lambda x:key("panel-family",x[0])):
        if family in taken or len(members)<2:
            continue
        q,a=None,None
        for seed in sorted(members,key=lambda i:key("query",rows[i]["idx"])):
            good=[k for k in members if rows[k]["text"]!=rows[seed]["text"] and rows[k]["page"]!=rows[seed]["page"]]
            if good:
                q=seed
                a=min(good,key=lambda i:key("support",rows[q]["idx"],rows[i]["idx"]))
                break
        if q is None:
            continue
        sa=float(matrix[q].multiply(matrix[a]).sum())
        borrowed=None
        for b,sb in sorted(neighbors[q],key=lambda p:(abs(p[1]-sa),p[0])):
            bf=rows[b]["source"]
            if abs(sb-sa)>.20 or bf in taken or bf==family:
                continue
            dup=[v for v in clusters[bf] if rows[v]["text"]!=rows[b]["text"] and rows[v]["page"]!=rows[b]["page"]]
            if not dup:
                continue
            copied=min(dup,key=lambda i:key("natural-copy",rows[b]["idx"],rows[i]["idx"]))
            sc=float(matrix[q].multiply(matrix[copied]).sum())
            dist=[(d,sd) for d,sd in neighbors[q]
                  if rows[d]["source"] not in taken|{family,bf} and abs(sd-sc)<=.10
                  and rows[d]["text"] not in {rows[a]["text"],rows[b]["text"],rows[copied]["text"]}]
            if dist:
                d,sd=min(dist,key=lambda p:(abs(p[1]-sc),p[0]))
                borrowed=(b,sb,copied,sc,d,sd,bf)
                break
        if borrowed is None:
            continue
        b,sb,c,sc,d,sd,bf=borrowed
        df=rows[d]["source"]
        taken.update((family,bf,df))
        cases.append(dict(period=rows[q]["period"],indices=(a,b,c,d),scores=(sa,sb,sc,sd)))
    return cases


def prepare(path,train,encoder,other=None):
    rows,provenance=evaluation(path,set(train),other)
    matrix=encoder.transform([row["text"][:3000] for row in rows]).tocsr()
    neighbors,pairs=nearest(matrix,[item["period"] for item in rows])
    cases=panels(rows,matrix,neighbors)
    return rows,[document(r["text"]) for r in rows],pairs,cases,provenance
