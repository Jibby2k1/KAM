"""Build candidate-constrained native TimeQA time swaps with verified spans."""
from datetime import datetime
import hashlib
from html import unescape
import itertools
import re
import unicodedata
from urllib.parse import unquote

FILES = {
    "train": "390b3a488f275b5fde62c966d336fca4c2233654c7b7cc9f7d8f47769f32d4e8",
    "dev": "7d851056974c2af85abc2167a4416a8b376a3f4e84541af488b6197edd76a4f7",
    "test": "848226a51b31ca71f888e48ee799f48e7490161fad551822285257bb8cc884dc",
}


def key(value):
    return " ".join(unicodedata.normalize("NFKC", unescape(unquote(value))).casefold().replace("_", " ").split())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def parse(t, end):
    if re.fullmatch(r"\d{4}", t):
        return 12 * int(t) + (11 if end else 0)
    if re.fullmatch(r"[A-Za-z]{3} \d{4}", t):
        try:
            value = datetime.strptime(t, "%b %Y")
        except ValueError:
            return None
        return 12 * value.year + value.month - 1
    return None


def observations(sample):
    for idx, (bounds, spans) in enumerate(sample["questions"]):
        date_a, date_b = bounds
        low, high = parse(date_a, False), parse(date_b, True)
        if low is None or high is None or low > high or not spans:
            continue
        values = {key(r["answer"]) for r in spans}
        if len(values) != 1 or not next(iter(values)):
            continue
        if not all(sample["paras"][r["para"]][r["from"]:r["end"]] == r["answer"] for r in spans):
            continue
        yield low, high, idx, (date_a, date_b), spans


def spans_in(text, answer):
    expression = r"(?<!\w)" + re.escape(answer) + r"(?!\w)"
    return [(m.start(), m.end()) for m in re.finditer(expression, text, flags=re.I)]


def construct(sample, counts):
    events = sorted(observations(sample))
    for old, new in itertools.pairwise(events):
        if old[1] >= new[0]:
            continue
        left, right = old[-1], new[-1]
        a, b = left[0]["answer"], right[0]["answer"]
        if key(a) == key(b) or spans_in(a, b) or spans_in(b, a):
            continue
        counts["eligible_two_intervals"] += 1
        same = sorted({s["para"] for s in left} & {s["para"] for s in right})
        if not same:
            continue
        # Admission depends on length only to keep each native context addressable.
        eligible = [p for p in same if len(sample["paras"][p].split()) <= 220]
        if not eligible:
            continue
        para = eligible[0]
        text = sample["paras"][para]
        gold = [[(s["from"], s["end"]) for s in side if s["para"] == para] for side in (left, right)]
        if any(x[0]<y[1] and y[0]<x[1] for x in gold[0] for y in gold[1]):
            continue
        # Preserve offsets from the source annotations. Include every additional
        # exact mention of either choice in the common paragraph.
        mention_sets = [sorted(set(spans_in(text, answer)) | set(witness))
                        for answer, witness in zip((a, b), gold)]
        counts["same_native_paragraph"] += 1
        counts["has_non_gold_repeated_mentions"] += any(
            set(mentions) - set(witness) for mentions, witness in zip(mention_sets, gold)
        )
        yield [sample["index"], sample["type"], sample["link"], para, text,
               [old[3], new[3]], [a, b], gold, mention_sets]
