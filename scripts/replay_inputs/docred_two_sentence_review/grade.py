"""Seal two blinded two-sentence DocRED verdict sets before joining the reserved truth."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

OPTIONS = {"A", "B", "BOTH", "UNCLEAR"}
DIRECT = {"EXPLICIT", "LOCAL_INFERENCE", "INSUFFICIENT"}
SIDES = ("A", "B")
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, document):
    with path.open("x") as out:
        json.dump(document,out,indent=2,sort_keys=True,allow_nan=False)
        out.write("\n")


def admitted(work):
    readiness = read(work / "readiness.json")
    assert len(readiness["reviewer_files_sha256"]) == 4
    assert readiness["items_each"] == sum(readiness["selected_pairs"].values()) * 2
    vault = work / "reviewers"
    for name,pin in readiness["reviewer_files_sha256"].items():
        assert digest(vault / name) == pin
    votes = {}
    for side in SIDES:
        packet = read(vault / f"packet-{side}.json")
        keys = {row["id"] for row in packet["items"]}
        assert len(keys) == readiness["items_each"]
        assert all(set(row) == {"id","A","B","evidence_sentences","relation"} for row in packet["items"])
        path = vault / f"votes-{side}.json"
        rows = read(path)
        assert len(rows) == len(keys)
        assert {row["id"] for row in rows} == keys
        assert all(set(row) == {"id","direction","directness"} and row["direction"] in OPTIONS
                   and row["directness"] in DIRECT for row in rows)
        votes[side] = {r["id"]:r for r in rows}
    return readiness,votes


def seal(work):
    _, votes = admitted(work)
    payload = {"grader_sha256":digest(Path(__file__)),
               "protocol_sha256":digest(HERE / "protocol.json"),
               "readiness_sha256":digest(work / "readiness.json"),
               "votes_sha256":{side:digest(work / "reviewers" / f"votes-{side}.json") for side in SIDES},
               "coverage_per_reviewer":{side:len(rows) for side,rows in votes.items()},
               "truth_read_by_code_at_seal":False}
    write(work / "votes-seal.json",payload)


def canonical(choice,gold):
    if choice in ("A","B"):
        return "publisher" if choice == gold else "reverse"
    return choice


def summarize(votes, targets, quotas):
    family_pairs = defaultdict(dict)
    observations = {}
    for side in SIDES:
        assert set(votes[side]) == set(targets[side])
        for key, row in votes[side].items():
            ref = targets[side][key]
            w,f,p = [ref[k] for k in ("witness_key","family","paired_source_key")]
            hit = canonical(row["direction"],ref["annotated_option"])
            record = observations.setdefault(w,{"family":f,"pair":p})
            assert (record["family"],record["pair"]) == (f,p)
            assert side not in record
            record[side] = (hit,row["directness"])
    for row in observations.values():
        assert all(s in row for s in SIDES)
        family_pairs[row["family"]].setdefault(row["pair"],[]).append(row)
    assert set(family_pairs) == set(quotas)
    answer = ("publisher", "EXPLICIT")
    outcomes = {}
    for family,groups in family_pairs.items():
        assert len(groups) == quotas[family]
        by_side = {s:Counter() for s in SIDES}
        agreement = Counter()
        for group in groups.values():
            assert len(group) == 2
            for row in group:
                for s in SIDES:
                    vote = row[s]
                    by_side[s]["direction_"+vote[0]] += 1
                    by_side[s]["directness_"+vote[1]] += 1
                    by_side[s]["explicit_publisher_witnesses"] += vote == answer
                agreement["equal_canonical_direction"] += row["A"][0] == row["B"][0]
                agreement["equal_directness"] += row["A"][1] == row["B"][1]
                agreement["both_explicit_publisher_witnesses"] += row["A"] == row["B"] == answer
            for s in SIDES:
                by_side[s]["explicit_publisher_pairs"] += all(row[s] == answer for row in group)
            agreement["both_explicit_publisher_pairs"] += all(row["A"] == row["B"] == answer for row in group)
        outcomes[family] = {"pairs":len(groups),"witnesses":2*len(groups),
                            "independent_blind_pass_by_reviewer":{s:dict(c) for s,c in by_side.items()},
                            "shared":dict(agreement)}
    return outcomes


def aggregate(work, output):
    seal_path = work / "votes-seal.json"
    sealed = read(seal_path)
    assert sealed["grader_sha256"] == digest(Path(__file__))
    assert sealed["protocol_sha256"] == digest(HERE / "protocol.json")
    assert sealed["readiness_sha256"] == digest(work / "readiness.json")
    for side,dig in sealed["votes_sha256"].items():
        assert digest(work / "reviewers" / f"votes-{side}.json") == dig
    readiness, votes = admitted(work)
    truth_path = work / "custody" / "truth-join.json"
    assert digest(truth_path) == readiness["custody_files_sha256"]["truth-join.json"]
    label_map = {
        side: {
            key: {
                "witness_key": value["source_witness_key"], "paired_source_key": value["pair_key"],
                "family": value["family"], "annotated_option": value["annotated_option"],
            }
            for key, value in contents.items()
        }
        for side, contents in read(truth_path).items()
    }
    outcomes = summarize(votes,label_map,readiness["selected_pairs"])
    required = 4
    stats = {"votes_seal_sha256":digest(seal_path),"truth_join_sha256":digest(truth_path),
             "scope":"two blinded assistant reviews, two masked evidence sentences with split endpoints per witness, original publisher train",
             "gate_minimum_explicit_complete_pairs_per_family":required,
             "passes":all(row["shared"]["both_explicit_publisher_pairs"] >= required for row in outcomes.values()),
             "families":outcomes,"trained_or_frozen_retriever_scored":False}
    write(output,stats)
    print({f:(r["shared"]["both_explicit_publisher_pairs"],r["pairs"]) for f,r in outcomes.items()},stats["passes"])


def fixture():
    votes, targets = {},{}
    for side in SIDES:
        votes[side],targets[side] = {},{}
        for witness in ("x","y"):
            key = side+witness
            gol = "A" if side=="B" else "B"
            targets[side][key]={"witness_key":witness,"family":"generated","paired_source_key":"p","annotated_option":gol}
            votes[side][key]={"id":key,"direction":gol,"directness":"EXPLICIT"}
    assert summarize(votes,targets,{"generated":1})["generated"]["shared"]["both_explicit_publisher_pairs"]==1
    votes["B"]["By"]["directness"] = "LOCAL_INFERENCE"
    out=summarize(votes,targets,{"generated":1})["generated"]["shared"]
    assert out["both_explicit_publisher_pairs"]==0 and out["equal_canonical_direction"]==2
    print("Opposite randomized labels, strict explicit witness and complete-pair fixtures passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fixture","seal","aggregate"))
    parser.add_argument("--work",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.phase=="fixture":
        fixture()
    elif args.phase=="seal":
        seal(args.work)
    else:
        aggregate(args.work,args.output)
