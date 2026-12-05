"""Frozen controlled views of each GrowOVER evidence witness."""
import hashlib
import re

PANEL_NAMES = ("native", "stress", "removed", "sham")


def hits(text, value):
    return list(re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


def panels(row, split, side):
    article, q, old, new, x, y = row
    values = sorted([old, new])
    target = (old, new)[side]
    text = (x, y)[side]
    digest = hashlib.sha256((article + q + str(side)).encode()).digest()
    a, b = values[::(1 if digest[0] % 2 else -1)]
    if split == "test":
        neutral = f"index terms retained for this page: {a} and {b}."
    else:
        neutral = f"the contents index lists these two terms: {a}; {b}."
    filler_words = "this note is included for filing and has no bearing on the entry".split()
    count = len(text.split())
    filler = " ".join(filler_words[i % len(filler_words)] for i in range(count))

    def compose(witness, extra):
        blocks = [witness, neutral, extra]
        if digest[1] % 2:
            blocks.reverse()
        return " ".join(part for part in blocks if part)

    return values, values.index(target), (
        text, compose(text, filler), compose("", filler), compose(text, "")
    )
