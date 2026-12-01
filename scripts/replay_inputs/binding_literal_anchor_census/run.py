"""Read visible literal role and title anchors on one pinned training-only panel."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata


WORDS=re.compile(r"[^\W_]+",re.UNICODE)
CLAUSES=re.compile(r"[.;\n\r!?]")
STOP=set("""a an and are about at as by corresponding did do documentary document documents does either
for from give get how i identify in is it its listed look matching named of on one or other out
passage passages please reading read return section see select show source tag tagged than that the
their this to under use using was were what when where which who whose with write you your
evidence search question find respond answer choose provide retrieve relevant associated applies""".split())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tokens(text):
    normalized=unicodedata.normalize("NFKC",text).casefold()
    return normalized,[(match.group(0),match.start(),match.end()) for match in WORDS.finditer(normalized)]


def title_span(note, title):
    _, name=tokens(title)
    name=[word for word,_,_ in name]
    if len(name)==0:
        return None
    candidates=[(i,i+len(name)) for i in range(len(note)-len(name)+1)
                if [word for word,_,_ in note[i:i+len(name)]]==name]
    return candidates[0] if len(candidates)==1 else None


def parse(request, note_text, title_pair):
    _,q=tokens(request)
    note,n=tokens(note_text)
    titles=[title_span(n,title) for title in title_pair]
    if any(interval is None for interval in titles):
        return None,"nonunique_title"
    lengths=[set(range(*interval)) for interval in titles]
    if lengths[0]&lengths[1]:
        return None,"overlapping_titles"
    q_count=Counter(word for word,_,_ in q)
    n_count=Counter(word for word,_,_ in n)
    outside=[]
    for index,(word,_,_) in enumerate(n):
        if index in lengths[0] or index in lengths[1]:
            continue
        if word.isalpha() and word not in STOP and q_count[word]==1 and n_count[word]==1:
            outside.append(index)
    if len(outside)!=1:
        return None,"no_unique_role"
    bind=outside[0]
    title_chars=[(n[lo][1],n[hi-1][2]) for lo,hi in titles]
    breaks=[m.start() for m in CLAUSES.finditer(note)
            if not any(lo<=m.start()<hi for lo,hi in title_chars)]

    def segment(char_index):
        return sum(point<char_index for point in breaks)

    same=[segment(n[bind][1])==segment(lo) for lo,_ in title_chars]
    gaps=[min(abs(bind-lo),abs(bind-hi+1)) for lo,hi in titles]
    nearest=None if gaps[0]==gaps[1] else int(gaps[1]<gaps[0])
    tiered=int(same[1]) if same[0]!=same[1] else nearest
    return {"nearest":nearest,"clause_then_nearest":tiered},"eligible"


def fixture():
    cases=[
        ("Choose the amber passage.","North House presents amber. Field Road presents cobalt.",
         ["North House","Field Road"],0),
        ("Choose the cobalt passage.","North House presents amber. Field Road presents cobalt.",
         ["North House","Field Road"],1),
        ("Find oak.","P. Hill is listed under oak; Field Rd is listed under pine.",
         ["P. Hill","Field Rd"],0),
        ("Find pine.","A. Hill is listed under oak; Field Rd is listed under pine.",
         ["A. Hill","Field Rd"],1),
    ]
    for request,note,titles,gold in cases:
        base,flag=parse(request,note,titles)
        assert flag=="eligible" and list(base.values())==[1,gold]
        swapped,flag=parse(request,note,titles[::-1])
        assert flag=="eligible" and list(swapped.values())==[0,1-gold]
        assert parse(request,"",titles)==(None,"nonunique_title")
    bad,_=parse("Find amber and oak.","Amber Row presents oak. Field Street presents pine. Oak?",
                ["Amber Row","Field Street"])
    assert bad is None


def outcomes(data):
    prediction_stage=[]
    for r in data:
        titles=tuple(item["name"] for item in r["keys"])
        group=[]
        for view in r["views"]:
            request,note=(view[key] for key in ("request","note"))
            pred,scope=parse(request,note,titles)
            rev,rev_scope=parse(request,note,titles[::-1])
            assert scope==rev_scope
            if pred is not None:
                assert all(rev[name]==(None if value is None else 1-value) for name,value in pred.items())
            assert parse(request,"",titles)[0] is None
            group.append((pred,scope))
        prediction_stage.append(group)
    prediction_commitment=digest(json.dumps(prediction_stage,sort_keys=True).encode())

    result={rule:Counter() for rule in ("nearest","clause_then_nearest")}
    reasons=Counter()
    for row,group in zip(data,prediction_stage):
        assert len(group)==len(row["views"])==4
        for pred,scope in group:
            reasons[scope]+=1
        for rule,stats in result.items():
            resolved=[]
            for pred,scope in group:
                resolved.append(None if pred is None else pred[rule])
            truths=[view["gold"] for view in row["views"]]
            stats["groups"]+=1
            stats["all_views_parse_eligible"]+=all(scope=="eligible" for _,scope in group)
            stats["all_views_determinate"]+=all(value is not None for value in resolved)
            stats["determinate_views"]+=sum(value is not None for value in resolved)
            stats["correct_views"]+=sum(value==truth for value,truth in zip(resolved,truths))
            stats["strict_joint_groups"]+=resolved==truths
    return result,reasons,prediction_commitment


def main(source, output):
    work=Path(__file__).resolve().parent
    lock=json.loads((work/"lock.json").read_bytes())
    assert digest((work/"protocol.json").read_bytes())==lock["protocol_sha256"]
    assert digest(Path(__file__).read_bytes())==lock["runner_sha256"]
    fixture()
    raw=source.read_bytes()
    assert digest(raw)==lock["source_sha256"]
    data=json.loads(raw)
    assert len(data)==768
    result,reasons,commitment=outcomes(data)
    assert len({row["id"] for row in data})==768
    decisions={arm:stats["all_views_parse_eligible"]>=.85*len(data)
               and stats["strict_joint_groups"]>=.85*len(data) for arm,stats in result.items()}
    payload=dict(lock_sha256=digest((work/"lock.json").read_bytes()),source_sha256=digest(raw),
                 prediction_commitment=commitment,training_only=True,independent_natural_test=False,
                 decisions=decisions,aggregate=result,reasons=reasons,order_parity_views=3072,no_note_correct_groups=0)
    with output.open("x") as file:
        file.write(json.dumps(payload,sort_keys=True,indent=2)+"\n")
    print(json.dumps(dict(aggregate=result,reasons=reasons,decisions=decisions),sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.train,args.output)
