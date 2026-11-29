"""Dependency-light BM25 ranking over pretokenized candidate counts."""
import math


def rank(query,blocks,weights,length,n_docs):
    # The key tokens and question are the only input to either score.
    unk=math.log1p((n_docs+.5)/.5)
    values=[]
    for i,counts in enumerate(blocks,start=1):
        terms_here=query & counts.keys()
        norm=1.2*(.25+.75*sum(counts.values())/length)
        bm25=sum(weights.get(w,unk)*2.2*counts[w]/(counts[w]+norm) for w in sorted(terms_here))
        values.append((i,len(terms_here),bm25))
    return {name:[x[0] for x in sorted(values,key=lambda a:(-a[j],a[0]))]
            for name,j in (("word_overlap",1),("bm25",2))}
