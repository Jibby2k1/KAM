"""Read CLARK-News revision values without showing the annotated evidence span."""
from bisect import bisect_left
from calendar import monthrange
from collections import Counter, defaultdict
from csv import DictReader
from dataclasses import dataclass
from datetime import date as CalendarDate, datetime
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata
from urllib.parse import urlsplit

PINS = {
    "external_sources.json": "7cced9f9757b46aa277e42da7df52a75b2e1196fdcc771d323178554ea7bc43b",
    "property_to_results.csv": "36f333cc7106014f50406b85830dd6f1cbfd6b65d135ab30dd2b2ca94b07c51c",
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def date(raw):
    day = None
    for form in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%SZ", "%m/%Y"):
        try:
            day = datetime.strptime(raw.strip(), form).date()
        except ValueError:
            continue
        break
    return day, form == "%m/%Y"


def url_key(raw):
    parsed = urlsplit(raw)
    return parsed.netloc.removeprefix("www.").casefold(), parsed.path.rstrip("/")


def matches(text, label):
    return list(re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text))


@dataclass(frozen=True)
class Article:
    url: tuple
    publish_date: CalendarDate
    month_precision: bool
    start: CalendarDate
    answer: str
    support: str
    text: str
    digest: str

    @property
    def sort_key(self):
        return self.start, self.publish_date, self.answer, self.url, self.digest


def load_pairs(directory):
    for name, wanted in PINS.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != wanted:
                raise ValueError(f"hash mismatch for {name}")
    source = json.loads((directory / "external_sources.json").read_text())
    documents = defaultdict(dict)
    for raw_url, versions in source.items():
        for record in versions.values():
            text = normalize(record["source_text"])
            digest = hashlib.sha256(text.encode()).hexdigest()
            day, _ = date(record["source_timestamp"])
            documents[url_key(raw_url)][(digest, day)] = text
    grouped = defaultdict(list)
    with (directory / "property_to_results.csv").open() as stream:
        for record in DictReader(stream):
            support, answer = (normalize(record[k]) for k in ("span", "objectLabel"))
            published, month = date(record["source_date"])
            start, _ = date(record["startDate"])
            if not (support and answer and published and start and matches(support, answer)):
                continue
            url = url_key(record["selected_link"])
            eligible = {}
            for (digest, day), text in documents[url].items():
                valid_day = day and (day == published or month and day.replace(day=1) == published)
                if valid_day and support in text:
                    eligible[digest] = text
            if eligible:
                digest = min(eligible)
                key = normalize(record["subjectLabel"]), normalize(record["propertyLabel"])
                grouped[key].append(Article(url, published, month, start, answer,
                                            support, eligible[digest], digest))
    pairs = []
    for key, articles in sorted(grouped.items()):
        ordered = sorted(set(articles), key=lambda d: (*d.sort_key, d.support))
        start_counts = Counter(d.start for d in ordered)
        for left, right in zip(ordered, ordered[1:]):
            if start_counts[left.start] != 1 or start_counts[right.start] != 1:
                continue
            previous_pub = left.publish_date
            if left.month_precision:
                # All days of the left month must precede the right publication interval.
                previous_pub = previous_pub.replace(
                    day=monthrange(previous_pub.year, previous_pub.month)[1]
                )
            if (left.start < right.start and previous_pub < right.publish_date
                    and left.answer != right.answer and left.url != right.url):
                pairs.append((key, left, right))
    return pairs


def seal(pairs):
    dev, test = [], []
    for pair in pairs:
        (dev if pair[0][1] == "member of sports team" else test).append(pair)
    subjects = {key[0] for key, *_ in test}
    hosts = {doc.url[0] for _, *docs in test for doc in docs}
    urls = {doc.url for _, *docs in test for doc in docs}
    digests = {doc.digest for _, *docs in test for doc in docs}
    dev = [(key, a, b) for key, a, b in dev if key[0] not in subjects
           and all(doc.url[0] not in hosts and doc.url not in urls and doc.digest not in digests
                   for doc in (a, b))]
    return dev, test


def terms(text):
    return set(re.findall(r"\w+", text))


def words(text):
    return list(re.finditer(r"\S+", text))


def covered(query, context):
    return len(query & context) / max(1, len(query))


def proximity(key, candidates, text):
    subject, relation = map(terms, key)
    seen = words(text)
    positional = [(w.start(), w.end()) for w in seen]
    scoring = {}
    starts = [start for start, _ in positional]
    for value in candidates:
        contributions = []
        for hit in matches(text, value):
            index = max(0, bisect_left(starts, hit.start() + 1) - 1)
            after = bisect_left(starts, hit.end())
            context = (
                text[positional[max(0, index - 24)][0]:hit.start()]
                + " " + text[hit.end():positional[min(len(seen) - 1, after + 23)][1]]
            )
            tokens = terms(context)
            contributions.append((covered(subject, tokens) + covered(relation, tokens)) / 2)
        if contributions:
            scoring[value] = max(contributions)
    if not scoring:
        return None, 0.0
    ordered = sorted(scoring, key=scoring.get, reverse=True)
    winner = ordered[0]
    margin = scoring[winner] - (scoring[ordered[1]] if len(ordered) == 2 else 0.0)
    return (winner, margin) if margin > 0 else (None, 0.0)


def mask(text, intervals):
    for start, end in sorted(intervals, reverse=True):
        text = text[:start] + " " + text[end:]
    return normalize(text)


def perturb(article, candidates):
    text = article.text
    support = [(event.start(), event.end()) for event in re.finditer(re.escape(article.support), text)]
    size = len(words(article.support))
    found = words(text)
    banned = support + [(m.start(), m.end()) for c in candidates for m in matches(text, c)]
    result = {"clean": text, "removal": mask(text, support)}
    for i in range(len(found) - size + 1):
        start, end = found[i].start(), found[i + size - 1].end()
        if all(end <= a or start >= b for a, b in banned):
            result["sham"] = mask(text, [(start, end)])
            break
    return result


def dev_cutoff(dev):
    checks = []
    for key, left, right in dev:
        candidates = sorted([left.answer, right.answer])
        for doc in (left, right):
            winner, score = proximity(key, candidates, doc.text)
            if winner:
                checks.append((score, winner == doc.answer))
    eligible = [(0, 2.0)]
    for score in sorted({s for s, _ in checks}):
        elected = [correct for s, correct in checks if s >= score]
        if 20 * elected.count(False) <= 2 * len(dev):
            eligible.append((len(elected), score))
    return max(eligible)[1]


def arm_outputs(pair, threshold):
    key, left, right = pair
    candidates = sorted([left.answer, right.answer])
    result = {}
    for doc in (left, right):
        result[doc.answer] = {}
        for panel, text in perturb(doc, candidates).items():
            singleton = [value for value in candidates if matches(text, value)]
            winner, margin = proximity(key, candidates, text)
            result[doc.answer][panel] = {
                "literal": singleton[0] if len(singleton) == 1 else None,
                "proximity": winner if winner and margin >= threshold else None,
                "true_present": doc.answer in singleton,
                "both_present": len(singleton) == 2,
            }
    return result


def interval(effects):
    grouped = defaultdict(list)
    for subject, effect in effects:
        grouped[subject].append(effect)
    clustered = list(grouped.values())
    rng = random.Random(6617)
    estimates = []
    for _ in range(4000):
        values = [effect for group in rng.choices(clustered, k=len(clustered)) for effect in group]
        estimates.append(sum(values) / len(values))
    estimates.sort()
    return [estimates[99], estimates[3899]]


def split_receipt(pairs):
    hash_input = [[key, a.url, a.digest, b.url, b.digest] for key, a, b in pairs]
    return {
        "pairs": len(pairs),
        "subjects": len({key[0] for key, *_ in pairs}),
        "relations": Counter(key[1] for key, *_ in pairs),
        "publisher_hostnames": len({doc.url[0] for _, *docs in pairs for doc in docs}),
        "digest": hashlib.sha256(json.dumps(hash_input, ensure_ascii=False).encode()).hexdigest(),
    }


def main(source, output):
    all_pairs = load_pairs(source)
    dev, test = seal(all_pairs)
    result = {"source_pins": PINS, "all": split_receipt(all_pairs),
              "calibration": split_receipt(dev), "test": split_receipt(test)}
    if len(dev) < 10 or len(test) < 20:
        result["decision"] = "stop_insufficient_disjoint_coverage"
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return
    threshold = dev_cutoff(dev)
    result["cutoff"] = threshold
    for split, pairs in (("calibration", dev), ("test", test)):
        results = defaultdict(Counter)
        effects = defaultdict(list)
        for pair in pairs:
            panels = arm_outputs(pair, threshold)
            subject = pair[0][0]
            for arm in ("literal", "proximity"):
                counters = results[arm]
                clean = []
                for answer, articles in panels.items():
                    for condition in ("clean", "removal", "sham"):
                        if condition not in articles:
                            continue
                        observation = articles[condition]
                        vote = observation[arm]
                        counters[f"{condition}_attempts"] += 1
                        counters[f"{condition}_correct"] += vote == answer
                        counters[f"{condition}_wrong"] += vote is not None and vote != answer
                        counters[f"{condition}_both_values_present"] += observation["both_present"]
                        counters[f"{condition}_gold_literal_present"] += observation["true_present"]
                    clean.append((answer, articles["clean"][arm]))
                    if "sham" in articles:
                        sham_correct = articles["sham"][arm] == answer
                        removal_correct = articles["removal"][arm] == answer
                        effects[arm].append((subject, int(sham_correct) - int(removal_correct)))
                        counters["paired_sham_correct"] += sham_correct
                        counters["paired_removal_correct"] += removal_correct
                counters["both_correct"] += all(vote == gold for gold, vote in clean)
                counters["confident_false_merge"] += (clean[0][1] is not None and clean[0][1] == clean[1][1])
                counters["exact_copy_certified_correctly"] += sum(vote == gold for gold, vote in clean)
        result[split]["arms"] = {}
        for arm, counters in results.items():
            samples = effects[arm]
            result[split]["arms"][arm] = {
                "counts": counters,
                "paired_effect_n": len(samples),
                "sham_minus_removal_correct": sum(x for _, x in samples) / len(samples) if samples else None,
                "sham_minus_removal_ci95": interval(samples) if samples else None,
            }
    ref = result["test"]["arms"]["literal"]["counts"]
    test_arm = result["test"]["arms"]["proximity"]
    versus = test_arm["counts"]
    passed = (
        20 * (versus["both_correct"] - ref["both_correct"]) >= len(test)
        and versus["confident_false_merge"] <= ref["confident_false_merge"]
        and (test_arm["sham_minus_removal_correct"] or 0) > 0
    )
    result["decision"] = "pass" if passed else "fail"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
