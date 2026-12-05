"""Measure retrievable gold texts and strict cross-host lexical overlap."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

from archive_sample import CACHE, ROOT, inputs
from audit import source

MIN_WORDS = 80
GRAM = 8
MAX_WORDS = 30_000


def tokens(lines):
    text = " ".join(lines)
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())[:MAX_WORDS]


def shingles(words):
    result = defaultdict(list)
    for i in range(len(words)-GRAM+1):
        result[tuple(words[i:i+GRAM])].append(i)
    return result


def compare(left, right):
    la, lb = shingles(left), shingles(right)
    common = la.keys() & lb.keys()
    containment = len(common)/max(1,min(len(la),len(lb)))
    longest = 0
    exemplar = None
    for gram in common:
        # Cap pathological repetition in the archive.
        for i in la[gram][:4]:
            for j in lb[gram][:4]:
                if i and j and left[i-1]==right[j-1]:
                    continue
                lim = min(len(left)-i, len(right)-j)
                match = GRAM
                while match < lim and left[i+match]==right[j+match]:
                    match += 1
                if match > longest or (match == longest and (i,j)<exemplar):
                    longest = match
                    exemplar = (i,j)
    return dict(shared_shingles=len(common), containment=containment, contiguous_words=longest,
                offsets=exemplar, candidate=longest>=48 or (containment>=.30 and len(common)>=20))


def archive_texts(path, idx, allowed):
    available = {}
    with path.open(encoding="utf-8") as f:
        for raw in f:
            row = json.loads(raw)
            assert int(row["claim_id"]) == idx, "archive content has the wrong claim"
            url = source(row["url"])
            if url not in allowed:
                continue
            words = tokens(row["url2text"])
            if len(words) >= MIN_WORDS:
                quality = (row["type"]=="gold", len(words))
                if url not in available or quality > available[url][0]:
                    available[url] = (quality, words)
    return available


def inspect(data, receipts):
    totals = Counter()
    records = []
    for group in receipts["samples"]:
        for item in group:
            idx = item["index"]
            row = data[idx]
            verdict = source(row.get("fact_checking_article"))
            same_question = []
            all_gold = set()
            for question_index, question in enumerate(row["questions"]):
                urls = {u for ans in question["answers"] if (u:=source(ans.get("source_url")))}
                if len({u[0] for u in urls}) >= 2:
                    all_gold.update(urls)
                    same_question.append((question_index, urls))
            path = CACHE / f"{idx}.json"
            with path.open("rb") as f:
                assert sha256(f.read()).hexdigest() == item["sha256"]
            texts = archive_texts(path, idx, all_gold)
            totals["claims"] += 1
            totals["gold_locators"] += len(all_gold)
            totals["usable_locators"] += len(texts)
            totals["usable_locators_from_gold_entry"] += sum(v[0][0] for v in texts.values())
            stats = Counter()
            for question_index, locators in same_question:
                for a, b in combinations(sorted(locators), 2):
                    if a[0]==b[0]:
                        continue
                    stats["candidate_pairs"] += 1
                    if a not in texts or b not in texts:
                        continue
                    stats["usable_pairs_unfiltered"] += 1
                    if verdict and verdict[0] in (a[0],b[0]):
                        continue
                    stats["usable_pairs_nonverdict"] += 1
                    overlap = compare(texts[a][1], texts[b][1])
                    if overlap["candidate"]:
                        stats["lexical_candidates"] += 1
                    records.append(dict(claim=idx, question=question_index, left=a, right=b, **overlap))
            totals.update(stats)
            for key in ("usable_pairs_unfiltered", "usable_pairs_nonverdict", "lexical_candidates"):
                totals["claims_with_" + key] += bool(stats[key])
    return dict(totals=totals, private_candidates=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    result=inspect(inputs(),json.loads(args.receipts.read_text()))
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,sort_keys=True)
        stream.write("\n")
    print(json.dumps(result["totals"],sort_keys=True))
