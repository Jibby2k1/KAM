#!/usr/bin/env python3
"""Count-only structural census of the pinned official HealthVer training CSV."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import unicodedata


ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"lock.json"
TRAIN_SHA="57668949f79d0f46e66d74df4b0bc9812cad4d5ad7c5dd03dfba008a608b3f2a"
BYTES=4303261
HEADER=("id","evidence","claim","label","topic_ip","question")
LABELS=("SUPPORTS","REFUTES","NEUTRAL")
EXPECTED={"SUPPORTS":3782,"REFUTES":2411,"NEUTRAL":4397}
WORD=re.compile(r"\w+")
BANDS=((24,47),(48,79),(80,127),(128,192))
WIDTH_MATCHES=("any_width","same_original_word_band","at_most_four_word_difference","exact_original_word_count")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,data):
    with path.open("x",encoding="ascii") as stream:
        stream.write(json.dumps(data,sort_keys=True,indent=2,ensure_ascii=True)+"\n")


def freeze(source):
    assert not LOCK.exists() and source.stat().st_size==BYTES and digest(source)==TRAIN_SHA
    write(LOCK,{"source_sha256":TRAIN_SHA,"source_length_bytes":BYTES,"script_sha256":digest(Path(__file__)),
          "protocol_sha256":digest(ROOT/"protocol.json"),
          "training_filename_commit_pinned":True,"training_header":list(HEADER),"published_class_histogram":EXPECTED,
          "word_normalization":"Unicode NFKC, casefold and Unicode word-token count. Use exact normalized token tuples for all collision grouping. No semantic or topical content inspection.",
          "graphs":["exact_normalized_claim_and_evidence","exact_normalized_claim_evidence_and_reported_topic_question"],
          "length_geometry":"Count same original 24–192 Unicode words by ContractNLI width-band boundaries as a structural analogy only. Independent source-token/whole-context verification remains a later gate. At-most-four and exact count refer to both decoys in candidate rows or all four snippets in twin polarity brackets.",
          "contradiction_controls":"Same exact claim with distinct support/refute snippets and optional two distinct publisher-neutral snippets. Never interpret neutral as irrelevant. Remove conflicting exact claim/evidence pairs before geometry. Independent label review remains separate.",
          "source_detail_disclosed":False})


def words(text):
    return tuple(WORD.findall(unicodedata.normalize("NFKC",text).casefold()))


def scope_key(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def distinct_rows(path,lock):
    candidate=defaultdict(lambda:{"labels":set(),"topic":set(),"question":set(),"rows":0})
    counts=Counter()
    missing=Counter()
    id_values=set()
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        assert tuple(reader.fieldnames)==HEADER
        for row in reader:
            assert set(row)==set(HEADER)
            label=row["label"].strip().upper()
            assert label in LABELS
            ident=row["id"].strip()
            assert ident and ident not in id_values
            id_values.add(ident)
            counts[label]+=1
            claim,evidence=words(row["claim"]),words(row["evidence"])
            assert claim and evidence
            topic,question=scope_key(row["topic_ip"]),words(row["question"])
            missing["topic_blank"]+=not bool(topic)
            missing["question_blank"]+=not bool(question)
            entry=candidate[(claim,evidence)]
            entry["labels"].add(label)
            if topic:
                entry["topic"].add(topic)
            if question:
                entry["question"].add(question)
            entry["rows"]+=1
    assert sum(counts.values())==len(id_values)==10590 and counts==lock["published_class_histogram"]
    return candidate,counts,missing


def component_graph(items,with_topic):
    parents=list(range(len(items)))
    def root(node):
        while node!=parents[node]:
            parents[node]=parents[parents[node]]
            node=parents[node]
        return node
    seen={}
    for i,((claim,evidence),row) in enumerate(items):
        features=[("claim",claim),("evidence",evidence)]
        if with_topic:
            features.extend(("topic",key) for key in row["topic"])
            features.extend(("question",key) for key in row["question"])
        for field in features:
            orig=seen.setdefault(field,i)
            parents[root(orig)]=root(i)
    return {pair:root(i) for i,(pair,row) in enumerate(items)}


def within_window(low,high,policy):
    if policy=="any_width":
        return True
    shares=any(a<=low<=high<=b for a,b in BANDS)
    if policy=="same_original_word_band":
        return shares
    return shares and high-low<=(0 if policy=="exact_original_word_count" else 4)


def paired_possible(a,b,neutral,policy,require_donors=True):
    low,high=sorted((len(a),len(b)))
    if not within_window(low,high,policy):
        return False
    if not require_donors:
        return True
    if policy=="any_width":
        return len(neutral)>=2
    lane,= [(lo,hi) for lo,hi in BANDS if lo<=low<=high<=hi]
    lo,hi=lane
    if policy=="same_original_word_band":
        return sum(lo<=len(x)<=hi for x in neutral)>=2
    width=0 if policy=="exact_original_word_count" else 4
    return any(sum(start<=len(x)<=min(hi,start+width) for x in neutral)>=2 for start in range(max(lo,high-width),low+1))


def donor_with_fixed_window(pos,neutral,policy):
    # Same window matcher as the opposing condition, specialized to a repeated width witness.
    return paired_possible(pos,pos,neutral,policy)


def geometry(pairs,graphs):
    claims=defaultdict(lambda:defaultdict(set))
    for (claim,evidence),row in pairs.items():
        if len(row["labels"])==1:
            label,=row["labels"]
            claims[claim][label].add(evidence)
    out={}
    for policy in WIDTH_MATCHES:
        paired,no_neutral,individual,sets=Counter(),set(),Counter(),defaultdict(set)
        paired_family={name:set() for name in graphs}
        polarity_family={name:{label:set() for label in LABELS[:2]} for name in graphs}
        for claim,types in claims.items():
            support,refute,neutral=(types[label] for label in LABELS)
            for label in LABELS[:2]:
                valid={evidence for evidence in types[label] if donor_with_fixed_window(evidence,neutral,policy)}
                individual[label]+=len(valid)
                if valid:
                    sets[label].add(claim)
                for name,ids in graphs.items():
                    polarity_family[name][label].update(ids[claim,e] for e in valid)
            if not support or not refute:
                continue
            for a in support:
                for b in refute:
                    assert a!=b
                    if not paired_possible(a,b,neutral,policy,False):
                        continue
                    no_neutral.add(claim)
                    if not paired_possible(a,b,neutral,policy):
                        continue
                    paired[claim]+=1
                    for name,ids in graphs.items():
                        assert ids[claim,a]==ids[claim,b]
                        paired_family[name].add(ids[claim,a])
        def counts_by_graph():
            result={}
            for name,pop in polarity_family.items():
                ss,rr=[pop[label] for label in LABELS[:2]]
                result[name]={"support_component_count":len(ss),"refute_component_count":len(rr),
                    "paired_support_refute_neutral_component_count":len(paired_family[name]),
                    "independent_balanced_polarity_quota_upper_bound":min(len(ss),len(rr),len(ss|rr)//2)}
            return result
        out[policy]={"matched_claims_support_and_refute":len(no_neutral),
            "matched_claims_support_refute_and_two_distinct_neutrals":len(paired),
            "opposing_distinct_evidence_pairs_with_two_matched_neutral_candidates":sum(paired.values()),
            "individual_evidence_with_two_matched_neutral_candidates":dict(individual),
            "normalized_claims_with_separate_matched_neutral_candidates":{label:len(sets[label]) for label in LABELS[:2]},
            "family_capacity":counts_by_graph()}
    return out


def graph_info(components):
    sizes=Counter(components.values())
    return {"component_count":len(sizes),"largest_component_size":max(sizes.values()),
            "largest_component_fraction":max(sizes.values())/len(components),
            "component_size_histogram":dict(Counter(map(str,sizes.values())))}


def fixture():
    def x(n):
        return ("test",)*n
    assert paired_possible(x(24),x(26),{x(24),x(25)}, "at_most_four_word_difference")
    assert not paired_possible(x(24),x(26),{x(24),x(25)}, "exact_original_word_count")
    assert paired_possible(x(192),x(191),{x(191),x(190)}, "at_most_four_word_difference")
    assert not paired_possible(x(47),x(48),{x(47),x(48)},"same_original_word_band")
    assert donor_with_fixed_window(x(24),{("fixture",)*24,("different",)*24},"exact_original_word_count")
    assert not donor_with_fixed_window(x(24),{x(24)},"exact_original_word_count")


def run(source,output):
    lock=json.loads(LOCK.read_bytes())
    assert lock["source_sha256"]==digest(source)==TRAIN_SHA and source.stat().st_size==lock["source_length_bytes"]==BYTES
    assert lock["script_sha256"]==digest(Path(__file__)) and lock["protocol_sha256"]==digest(ROOT/"protocol.json")
    fixture()
    pairs,counts,missing=distinct_rows(source,lock)
    raw=list(pairs.items())
    ambiguous={pair:row for pair,row in raw if len(row["labels"])>1}
    clean={pair:row for pair,row in raw if pair not in ambiguous}
    base=component_graph(raw,False)
    topical=component_graph(raw,True)
    assert len(set(topical.values()))<=len(set(base.values()))
    report=geometry(clean,{"claim_evidence":base,"claim_evidence_reported_topic_question":topical})
    assert all(report["any_width"]["family_capacity"][name]["paired_support_refute_neutral_component_count"]>=
        report["exact_original_word_count"]["family_capacity"][name]["paired_support_refute_neutral_component_count"]
        for name in ("claim_evidence","claim_evidence_reported_topic_question"))
    cohort_claims=defaultdict(set)
    dual_evidence=defaultdict(set)
    for (claim,evidence),row in clean.items():
        cohort_claims[claim].update(row["labels"])
        dual_evidence[evidence].update(row["labels"])
    exact={"unique_normalized_claims":len({c for c,_ in pairs}),"unique_normalized_evidence_snippets":len({e for _,e in pairs}),
            "unique_normalized_claim_evidence_pairs":len(pairs),"rows_above_unique_normalized_pairs":sum(counts.values())-len(pairs),
            "normalized_pairs_with_conflicting_labels":len(ambiguous),"rows_in_conflicting_pairs":sum(row["rows"] for row in ambiguous.values()),
            "normalized_claims_with_both_support_and_refutation":sum(set(LABELS[:2])<=status for status in cohort_claims.values()),
            "evidence_snippets_used_as_support_and_refutation_for_some_claims":sum(set(LABELS[:2])<=status for status in dual_evidence.values()),
            "unique_neutral_rows_excluding_normalized_conflicts":sum(row["labels"]=={"NEUTRAL"} for row in clean.values())}
    safe={"protocol":"kam-ld09-ld12-healthver-train-only-source-qualification-v1",
          "lock_sha256":digest(LOCK),"training_file":{"sha256":TRAIN_SHA,"bytes":BYTES},"published_label_counts_exactly_replayed":counts,
          "normalized_exact_relationships":exact,"publisher_question_count":len({v for row in pairs.values() for v in row["question"]}),
          "publisher_topic_code_count":len({v for row in pairs.values() for v in row["topic"]}),
          "missing_provenance_fields":missing,"native_report_identifier_field_available":False,
          "native_evidence_offset_field_available":False,"source_independent_families_certified":False,
          "support_refute_evidence_word_counts":{
              label:{"min":min(lengths),"median":median(lengths),"max":max(lengths),"in_words_24_192":sum(24<=n<=192 for n in lengths)}
              for label in LABELS for lengths in [[len(e) for (c,e),r in clean.items() if r["labels"]=={label}]]},
          "graph_coverage":{"exact_normalized_claim_and_evidence":graph_info(base),"with_publisher_topic_question":graph_info(topical)},
          "geometry":report,"publisher_test_or_development_opened":0,"model_or_review_activity":0,
          "notes":"Counts certify local geometry in the released claim/snippet table. Report identifiers and evidence offsets are not fields in this table. Publisher neutral status is nondecisive for the claim. Confirm evidence sufficiency, provenance and independent groups before any fit."}
    write(output,safe)


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate.json")
    a=parser.parse_args()
    if a.stage=="freeze":
        freeze(a.source)
    else:
        run(a.source,a.output)
