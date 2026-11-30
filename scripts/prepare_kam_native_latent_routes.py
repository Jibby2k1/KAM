#!/usr/bin/env python3
"""Freeze paired original questions and crossed natural two-hop evidence."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
from zipfile import ZipFile

from audit_kam_natural_data import digest, rank, stable, words
from augment_kam_evidence_binding import known_bindings, prior_text, twowiki_cases
from eval_kam_binding_contextual_control import checked_rows
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import contains, dataset, normal, reserve_musique_titles, title_aliases
from prepare_kam_musique_endpoint_pairs import candidate, compatible
from prepare_kam_native_musique import MEMBERS
from run_kam_evidence_binding import fixture, read

PROTOCOL = "kam-native-latent-routes-v1"
CORPORA = ("hotpot","twowiki")
TARGET = 128


def musique_pairs(path,reserved,used):
    from collections import deque

    families=defaultdict(list)
    with ZipFile(path) as z, z.open(MEMBERS["train"]) as stream:
        for line in stream:
            row=json.loads(line)
            if row["id"] in reserved or not row["id"].startswith("2hop__"):
                continue
            case=candidate(row)
            if case is None:
                continue
            identities={case["id"],normal(case["question"])}
            for payload in case["evidence"]:
                identities.update(title_aliases(payload["title"]))
            if used.isdisjoint(identities):
                families[case["family"]].append((case,identities))
    family_count=len(families)
    queues={family:deque(sorted(items,key=lambda m:stable(PROTOCOL+m[0]["id"])))
            for family,items in sorted(families.items(),key=lambda row:stable(row[0]))}

    def choose(queue):
        while len(queue)>1:
            case,left=queue.popleft()
            if used&left:
                continue
            for b,right in islice(queue,96):
                if not (left&right or used&right) and compatible(case,b):
                    used.update(left|right)
                    return case,b
        return None

    out=[]
    while queues and len(out)<TARGET:
        for family in tuple(queues):
            pair=choose(queues[family])
            if pair is None:
                del queues[family]
                continue
            made=[]
            for case in pair:
                earlier,endpoint=case["evidence"]
                made.append({"id":case["id"],"question":case["question"],"earlier":earlier["title"]+". "+earlier["body"],
                             "endpoint":endpoint["title"]+". "+endpoint["body"],"endpoint_title":endpoint["title"],
                             "answers":case["answers"],"bridge":case["anchor"]})
            ident=stable(PROTOCOL+made[0]["id"]+made[1]["id"])
            out.append({"id":ident,"family":stable(family),"questions":made})
            if len(out)==TARGET:
                break
    return out,family_count


def hotpot_cases(sources,reserved,used,codec):
    from collections import deque
    from prepare_kam_evidence_binding import tokens
    from prepare_kam_long_hotpot_transfer import candidate as bridge_candidate, documents

    eligible=[]
    for raw in dataset(sources):
        if raw["id"] in reserved or raw["type"]!="bridge" or raw["level"]!="hard":
            continue
        context,facts=raw["context"],raw["supporting_facts"]
        row=raw|{"_id":raw["id"],"context":list(zip(context["title"],context["sentences"],strict=True)),
                 "supporting_facts":list(zip(facts["title"],facts["sent_id"],strict=True))}
        if any(aliases & used for aliases in map(title_aliases,facts["title"])):
            continue
        c=bridge_candidate(row,documents(row),"publisher-train")
        if c is None:
            continue
        gold_earlier,gold_end=c["earlier"],c["gold"]
        alias=normal(c["anchor"])
        answer=normal(c["answers"][0])
        options=[c["foil"],*c["distractors"]]
        aliases={p["id"] for p in options if any(title in used for title in title_aliases(p["title"]))}
        options=[p for p in options if p["id"] not in aliases]
        if len(options)<2:
            continue

        def visible(doc):
            return doc["title"]+". "+doc["body"]

        earlier, endpoint=visible(gold_earlier),visible(gold_end)
        if any(len(tokens(codec,"passage",d))>384 for d in (earlier,endpoint)):
            continue
        pairs=[]
        for first in options:
            first_text=visible(first)
            if contains(normal(first_text),alias) or contains(normal(first_text),answer):
                continue
            for second in options:
                norm=normal(second["title"])
                if first==second or len(words(norm))<2 or contains(normal(c["question"]),norm):
                    continue
                if not contains(normal(first_text),norm):
                    continue
                second_text=visible(second)
                if max(len(tokens(codec,"passage",v)) for v in (first_text,second_text))>384:
                    continue
                linked=contains(normal(earlier),norm)
                pairs.append({"first":first,"second":second,"linked":linked,
                              "texts":(first_text,second_text)})
        if not pairs:
            continue
        order=rank(c["question"],[" ".join(pair["texts"]) for pair in pairs],limit=len(pairs))
        identities={raw["id"],normal(c["question"]),*title_aliases(gold_earlier["title"]),*title_aliases(gold_end["title"])}
        eligible.append((stable(PROTOCOL+raw["id"]),c,identities,earlier,endpoint,[pairs[i] for i in order]))
    eligible.sort(key=lambda x:x[0])
    results=[]
    counts=Counter()
    remaining=deque(eligible)
    while remaining and len(results)<192:
        key,c,seen,early,end,opts=remaining.popleft()
        if seen&used:
            continue
        for r in opts:
            foil=set().union(*(title_aliases(r[field]["title"]) for field in ("first","second")))
            if foil&(seen|used) or counts[r["linked"]]>=(96 if r["linked"] else 144):
                continue
            thresholds=[int(key[i],16)%2 for i in (1,2)]
            former=[early,r["texts"][0]][::(-1 if thresholds[0] else 1)]
            latter=[end,r["texts"][1]][::(-1 if thresholds[1] else 1)]
            results.append({"id":key,"family":key,"linked_end_foil":r["linked"],
                "questions":[{"id":c["id"],"question":c["question"],"early_candidates":former,
                              "end_candidates":latter,"gold":thresholds}]})
            counts[r["linked"]]+=1
            used.update(seen|foil)
            break
    return results,{"possible_questions":len(eligible),"selected_linked":counts[True],"selected_unlinked":counts[False]}


def freeze(a):
    from tokenizers import Tokenizer

    lock=a.binding/"frozen"/"binding-manifest.json"
    parent=read(lock)
    assert parent["source_musique"]==digest(a.musique) and parent["supplement"]["twowiki_source"]["sha256"]==digest(a.twowiki)
    assert parent["supplement"]["new_reservations_sha256"]==digest(a.reserved)
    assert digest(a.tokenizer)==parent["encoder"]["files"]["tokenizer.json"]
    assert parent["pilot_sha256"]==digest(a.pilot)
    assert parent["source_hotpotqa"]=={"train":[digest(p) for p in a.hotpot],"dev":[digest(p) for p in a.hotpot_dev]}
    codec=Tokenizer.from_file(str(a.tokenizer))
    layout=a.layout/"layout-manifest.json"
    recent=read(layout)
    previous=[fixture(a.binding,parent,x) for x in parent["panels"]]
    previous.extend(checked_rows(a.language,name,codec)[1] for name in ("hotpot","twowiki"))
    assert recent["parent_binding_sha256"]==digest(lock)
    assert recent["reserved_language_sha256"]==digest(a.language/"language-manifest.json")
    for source in ("hotpot","twowiki"):
        p=a.layout/f"layout-{source}.json"
        assert digest(p)==recent["panels"][source]["fixture_sha256"]
        previous.append(read(p))
    ids=set(a.reserved.read_text().split()) | {key["id"] for rows in previous for row in rows if "keys" in row for key in row["keys"]}
    used=set().union(*(known_bindings(rows) for rows in previous),reserve_musique_titles(a.musique,ids),
                     prior_text([*a.hotpot,*a.hotpot_dev,a.twowiki],ids))
    pilot=read(a.pilot)
    for row in pilot["pilot_reservations"]:
        used.update({row["id"],*title_aliases(row["endpoint_title"])})
    candidates,mu_relations=musique_pairs(a.musique,ids,used)
    old,available=twowiki_cases(a.twowiki,codec,ids,used)
    next_wiki=[]
    for row in old:
        questions=[{"id":m["id"],"question":m["question"],"earlier":m["earlier"],"endpoint":m["endpoint"],
                    "endpoint_title":m["titles"][-1],"answers":[m["answer"]],"bridge":m["bridge"]}
                   for m in row["members"]]
        next_wiki.append({"id":row["id"],"family":row["family"],"questions":questions})
    a.output.mkdir(parents=True,exist_ok=True)
    cohorts={}
    admitted=set()
    hotpot,hot_capacity=hotpot_cases([*a.hotpot,*a.hotpot_dev],ids,used,codec)
    wiki=[]
    for row in next_wiki:
        early=[q["earlier"] for q in row["questions"]]
        end=[q["endpoint"] for q in row["questions"]]
        flip_e,flip_d=(int(row["id"][i],16)%2 for i in (1,2))
        forms=[{"id":q["id"],"question":q["question"],
                "early_candidates":early[::(-1 if flip_e else 1)],"end_candidates":end[::(-1 if flip_d else 1)],
                "gold":[i^flip_e,i^flip_d]} for i,q in enumerate(row["questions"])]
        wiki.append({"id":row["id"],"family":row["family"],"questions":forms})
    for name,rows in (("hotpot",hotpot),("twowiki",wiki)):
        assert rows
        questions={q["id"] for row in rows for q in row["questions"]}
        assert len(questions)==sum(len(row["questions"]) for row in rows) and not (questions&ids or questions&admitted)
        admitted.update(questions)
        path=a.output/f"route-{name}.json"
        write_json(path,rows)
        families=Counter(row["family"] for row in rows)
        cohorts[name]={"group_ids":[r["id"] for r in rows],"question_ids":sorted(questions),
                       "input_sha256":digest(path),"family_counts":dict(families),
                       "meets_size":len(rows)>=96 and len(families)>=25}
        print(name,len(rows),len(families),cohorts[name]["meets_size"],flush=True)
    write_json(a.output/"route-manifest.json",
               {"protocol":PROTOCOL,"sources":{"musique":digest(a.musique),"twowiki":digest(a.twowiki)},
                "frozen_binding_sha256":digest(lock),"frozen_layout_sha256":digest(layout),
                "prior_ids_sha256":digest(a.reserved),"panels":cohorts,
                "capacity":{"musique":{"candidate_families":mu_relations,"pairs":len(candidates)},"twowiki":{"candidate_families":len(available)},"hotpot":hot_capacity}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("binding","layout","language","reserved","musique","twowiki","tokenizer","pilot","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--hotpot",type=Path,action="append",required=True)
    p.add_argument("--hotpot-dev",type=Path,action="append",required=True)
    freeze(p.parse_args())
