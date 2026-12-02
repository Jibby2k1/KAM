"""Independently traverse the metadata graph and recheck the released count-only receipt."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from capacity import author_keys, litbank_works, pdnc_works, previous, read_authorities, title_keys, us_ebook, write


AGGREGATE = "e1993da4cb048b91e32efcb122266b818654a75076a71daa69ec2d22fc70fd33"


def linked(x,y,weak):
    return bool(x.titles.intersection(y.titles) or x.full_credits.intersection(y.full_credits)
                or x.ebook is not None and x.ebook==y.ebook or x.author_code is not None and
                (x.corpus,x.author_code)==(y.corpus,y.author_code)
                or weak and x.ambiguity_credits.intersection(y.ambiguity_credits))


def traversal(works, old, weak):
    graph=[[] for _ in works]
    links=0
    for i,j in combinations(range(len(works)),2):
        if linked(works[i],works[j],weak):
            graph[i].append(j)
            graph[j].append(i)
            links+=1
    blocked=set()
    historical_id=old["historically_reserved_ids"]
    historical_title=old["historically_reserved_titles"]
    historical_author=old["historically_reserved_credits"]
    historical_weak=old["ambiguous_historical_credits"]
    for i,w in enumerate(works):
        if (w.ebook in historical_id or any(t in historical_title for t in w.titles)
                or any(a in historical_author for a in w.full_credits)
                or weak and any(a in historical_weak for a in w.ambiguity_credits)):
            blocked.add(i)
    available=set(range(len(works)))
    counts={"metadata_components":0,"metadata_components_touched_known_prior":0,
           "metadata_components_missing_author_identity_after_prior_exclusion":0,
           "eligible_metadata_component_ceiling":0,"multi_publisher_components_before_exclusion":0,
           "multi_publisher_components_after_exclusion":0}
    while available:
        queue=[available.pop()]
        group=[]
        while queue:
            i=queue.pop()
            group.append(i)
            for j in graph[i]:
                if j in available:
                    available.remove(j)
                    queue.append(j)
        mixed=len({works[i].corpus for i in group})>1
        counts["metadata_components"]+=1
        counts["multi_publisher_components_before_exclusion"]+=mixed
        if any(i in blocked for i in group):
            counts["metadata_components_touched_known_prior"]+=1
        elif any(not (works[i].full_credits or works[i].author_code) for i in group):
            counts["metadata_components_missing_author_identity_after_prior_exclusion"]+=1
        else:
            counts["eligible_metadata_component_ceiling"]+=1
            counts["multi_publisher_components_after_exclusion"]+=mixed
    return counts,links


def main(args):
    assert author_keys("Elodie Valënne")==author_keys("Valënne, Elodie")
    assert author_keys("B. Argentis")[1]==author_keys("Argentis, Beren")[1]
    assert not author_keys("unknown")[0]
    assert title_keys("The Fictional Test: Another subtitle")=={"fictional test","fictional test another subtitle"}
    assert us_ebook("https://www.gutenberg.org/ebooks/121") == "121"
    assert us_ebook("https://www.gutenberg.ca/ebooks/121") is None
    raw=args.aggregate.read_bytes()
    assert sha256(raw).hexdigest()==AGGREGATE
    result=json.loads(raw)
    _,_,blobs=read_authorities(args)
    lit=litbank_works(blobs["litbank-README.md"])
    pd,_=pdnc_works(blobs)
    old=previous(args)
    graphs={}
    for weak,mode in ((False,"exact_metadata_grouping"),(True,"surname_given_initial_ambiguity_sensitivity")):
        graphs[mode]={}
        for source,works in (("litbank",lit),("pdnc",pd),("union",lit+pd)):
            counts,links=traversal(works,old,weak)
            assert all(v==result[mode][source][k] for k,v in counts.items())
            graphs[mode][source]={"graph_edges":links,"graph_vertices":len(works),"component_counts_match":True}
    print(write(args.output,{"passed":True,"independent_method":"direct all-pairs graph then breadth traversal",
          "author_and_title_normalization_fixtures":6,"graphs":graphs,"aggregate_sha256":AGGREGATE,
          "story_or_annotation_files_opened":False,"work_author_rows_exported":False}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("aggregate","pointers","metadata","e205","e160","e176","archive","output"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
