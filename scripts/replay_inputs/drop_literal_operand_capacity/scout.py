"""Count structurally auditable DROP cases before any human packet or scoring."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
WORD = re.compile(r"[a-z0-9]+")
BREAK = re.compile(r"(?<=[.!?;])\s+|[\r\n]+")
FORM = re.compile(r"^\s*how many (?:(more|fewer|less) yards|yards (more|fewer|longer|shorter))\s+(.+)$",re.I)
QUANTITY = re.compile(r"(?<![\w.,+\-])([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\s*[-‐‑–]\s*|\s+)yards?\b",re.I)
INTEGER = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+")
STOP = set(("a an and as at by did do does for from had has have he her his how in is it its many more fewer less "
            "yard yards long longer short shorter of on or she than that the their them they this to was were "
            "what when which who with would team game quarter season").split())
REVERSE = {"fewer","less","shorter"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(salt,kind,value):
    return sha256(f"{salt}\0{kind}\0{value}".encode()).hexdigest()


def clean(s):
    return unicodedata.normalize("NFKC",unescape(s)).casefold()


def words(s):
    return WORD.findall(clean(s))


def windows(tokens,size):
    return list(zip(*(tokens[i:] for i in range(size)),strict=False))


def qualify_components(documents):
    ids = list(documents)
    inverse = defaultdict(list)
    by_text = {}
    by_title = {}
    shards = []
    parent = list(range(len(ids)))
    counts = Counter()
    def find(p):
        while p != parent[p]:
            p, parent[p] = parent[p], parent[parent[p]]
        return p
    def union(p,q):
        p,q = find(p),find(q)
        if p != q:
            parent[q] = p
            return True
        return False
    for i,source in enumerate(ids):
        raw = documents[source]
        txt = words(raw["passage"])
        token_hash = sha256(" ".join(txt).encode()).digest()
        if token_hash in by_text and union(i,by_text[token_hash]):
            counts["exact_text_joins"] += 1
        by_text[token_hash] = i
        for field in ("title","page_id","article_id","article_title","url"):
            if raw.get(field) is None or not str(raw[field]).strip():
                continue
            identity = (field," ".join(words(str(raw[field]))))
            if identity in by_title and union(i,by_title[identity]):
                counts["explicit_source_joins"] += 1
            by_title[identity] = i
            counts[f"nonempty_{field}"] += 1
        gram = set(windows(txt,5))
        tally = Counter(j for g in gram for j in inverse[g])
        for j,same in tally.items():
            if same>=12 and same*5>=4*min(len(gram),shards[j]) and union(i,j):
                counts["near_duplicate_joins"] += 1
        for g in gram:
            inverse[g].append(i)
        shards.append(len(gram))
    components = defaultdict(list)
    for i,s in enumerate(ids):
        components[find(i)].append(s)
    return list(components.values()),dict(counts)


def quantity(clause):
    result = [int(g.replace(",","")) for g in QUANTITY.findall(clause)]
    return result[0] if len(result)==1 and result[0]>0 else None


def consensus(qa):
    result = []
    for d in [qa["answer"],*qa.get("validated_answers",[])]:
        val = d.get("number","")
        if not isinstance(val,str) or not INTEGER.fullmatch(val.strip()) or d.get("spans",[]) or any(d.get("date",{}).values()):
            return None
        result.append(int(val.replace(",","")))
    return result[0] if len(set(result))==1 and result[0]>0 else None


def split_question(question):
    m = FORM.fullmatch(clean(question))
    if not m:
        return None
    direction,before_than = m[1] or m[2],m[3]
    halves = re.split(r"\bthan\b",before_than)
    if len(halves)!=2:
        return None
    return direction,halves


def anchors(parsed,parts):
    lex = [words(c) for c in parts]
    # Track occurrences in all clauses, including clauses without a quantity.
    observed = defaultdict(list)
    for pos,tokens in enumerate(lex):
        for n in range(2,6):
            for term in windows(tokens,n):
                observed[term].append(pos)
    options = []
    for half in parsed[1]:
        old = words(half)
        role_anchors = {term for n in range(2,6) for term in windows(old,n)
                        if all(u.isalpha() for u in term) and
                        sum(n not in STOP and len(n)>=3 for n in term)>=2}
        possible = {observed[term][0] for term in role_anchors if len(observed[term])==1}
        options.append(possible)
    return options,[len(u) for u in lex]


def inspect(qa,parts):
    parsed = split_question(qa["question"])
    if parsed is None:
        return "question_pattern"
    values = [quantity(c) for c in parts]
    if sum(v is not None for v in values)<2:
        return "too_few_single_quantity_clauses"
    options,lengths = anchors(parsed,parts)
    if any(len(inds)!=1 or values[next(iter(inds))] is None for inds in options):
        return "no_unique_literal_role_anchors"
    u,v = [next(iter(x)) for x in options]
    if u==v:
        return "both_roles_in_one_clause"
    w,z = values[u],values[v]
    truth = (z-w) if parsed[0] in REVERSE else (w-z)
    gold = consensus(qa)
    if gold is None:
        return "numeric_answers_disagree_or_nonpositive"
    if truth != gold or not truth:
        return "literal_difference_disagrees"
    if any(str(t) in words(qa["question"]) for t in (w,z,gold)):
        return "question_exposes_quantity_or_answer"
    decoys = [i for i,x in enumerate(values) if i!=u and i!=v and x is not None and x not in (w,z,gold)]
    target = lengths[u]+lengths[v]
    if not any(abs(lengths[a]+lengths[b]-target)<=2 and values[a]!=values[b] for a,b in combinations(decoys,2)):
        return "no_distinct_same_unit_sham_pair"
    return "qualified"


def report(raw,protocol):
    c,components = protocol["components"],protocol["structural_floor"]
    salt = c["hash_salt"]
    groups,meta = qualify_components(raw)
    order = sorted(groups,key=lambda g:(key(salt,"source-component","\0".join(sorted(g))),sorted(g)))
    chosen = order[:c["roster_component_max"]]
    assert len(chosen)==c["audit_development_reserve"]+c["candidate_holdout_reserve"]
    reserve = Counter()
    phases = {}
    boundary=c["audit_development_reserve"]
    for phase,groups in (("audit_development",chosen[:boundary]),("candidate_holdout",chosen[boundary:])):
        counts=Counter()
        qualified_components=0
        for group in groups:
            found=[]
            for orig in sorted(group):
                item=raw[orig]
                parts=BREAK.split(clean(item["passage"]).strip())
                for q in item["qa_pairs"]:
                    outcome=inspect(q,parts)
                    counts[outcome]+=1
                    if outcome=="qualified":
                        found.append(key(salt,"qa",str(q["query_id"])))
            if found:
                reserve[phase]+=1
                qualified_components+=bool(min(found))
        phases[phase]={"components_in_roster":len(groups),"structurally_qualified_components":qualified_components,
                       "qa_dispositions":dict(counts),"required_components":components[phase]}
    go=all(reserve[a]>=p["required_components"] for a,p in phases.items())
    return {"publisher_dev_passages":len(raw),"joined_components":len(order),"component_metadata":meta,
            "bounded_roster_components":len(chosen),"selected_passages":sum(len(x) for x in chosen),
            "phase_counts":phases,"structural_capacity_pass":go,
            "external_cross_benchmark_overlap":{"status":"pending independent metadata coverage" if go else "not reached after structural stop",
                                                "inventoried_datasets":protocol["external_overlap"]["inventory"]},
            "maximum_reviewable_components_if_distinct":sum(reserve.values()),
            "registered_future_review_count_if_full_floor_met":sum(components[a] for a in phases)*2,
            "human_review_packets_written":0,"generated_evaluation_prompts":0,"model_outputs":0,
            "publisher_hidden_test_members_opened":0}


def fixture():
    clauses = [
        "The Western Falcons gained 90 yards after halftime.",
        "The Eastern Bears advanced 58 yards in response.",
        "The Coastal Kings recorded 43 yards before halftime.",
        "The Alpine Stars reached 13 yards on offense.",
    ]
    def qa(q,value,alt=None):
        data={"question":q,"answer":{"number":str(value)}}
        if alt is not None:
            data["validated_answers"]=[{"number":str(alt)}]
        return data
    q="How many more yards did the Western Falcons gain than the Eastern Bears?"
    r="How many fewer yards did the Eastern Bears gain than the Western Falcons?"
    tests={
      "accepted":inspect(qa(q,32),clauses),
      "accepted_reversed_comparison":inspect(qa(r,32),clauses),
      "reject_gold_mismatch":inspect(qa(q,31),clauses),
      "reject_nonconsensus_number":inspect(qa(q,32,31),clauses),
      "reject_duplicate_role":inspect(qa(q,32),clauses+["The Western Falcons appeared twice."]),
      "reject_multi_quantity_clause":inspect(qa(q,32),[clauses[0]+" It gave 22 yards back."]+clauses[1:]),
      "reject_missing_sham":inspect(qa(q,32),clauses[:3]),
      "reject_operation":inspect(qa("How many total yards did the Western Falcons gain?",90),clauses),
    }
    expected=("qualified","qualified","literal_difference_disagrees","numeric_answers_disagree_or_nonpositive",
              "no_unique_literal_role_anchors","no_unique_literal_role_anchors","no_distinct_same_unit_sham_pair","question_pattern")
    assert tuple(tests.values())==expected, tests
    sample={"a":{"passage":" ".join(str(n) for n in range(40))},
            "b":{"passage":" ".join(str(n) for n in range(4,44))},
            "c":{"passage":"entirely new foreign paragraph vocabulary"}}
    groups,_=qualify_components(sample)
    assert {frozenset(g) for g in groups}=={frozenset(("a","b")),frozenset(("c",))}
    return {"checks":tests,"component_containment_fixture":True}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    tests=fixture()
    if args.archive is not None:
        lock=read(BASE/"execution-lock.json")
        assert lock=={n:digest(BASE/n) for n in ("protocol.json","scout.py")} 
        protocol=read(BASE/"protocol.json")
        info=protocol["official_archive"]
        assert args.archive.stat().st_size==info["bytes"] and digest(args.archive)==info["sha256"], "Official archive bytes differ"
        with ZipFile(args.archive) as archive:
            selected=archive.getinfo(info["member"])
            assert selected.file_size<=info["member_uncompressed_cap"] and not selected.is_dir()
            with archive.open(selected) as member:
                raw=json.load(member)
        output=report(raw,protocol)
        output.update({"execution_sha256":digest(BASE/"execution-lock.json"),"official_archive_sha256":info["sha256"],
                       "member_size_bytes":selected.file_size,"fixture":tests})
    else:
        output=tests
    with args.output.open("x") as f:
        json.dump(output,f,sort_keys=True,indent=2)
        f.write("\n")
    print("Source structural floor:",output["structural_capacity_pass"]) if args.archive else print("Passed generated structural fixtures.")


if __name__=="__main__":
    main()
