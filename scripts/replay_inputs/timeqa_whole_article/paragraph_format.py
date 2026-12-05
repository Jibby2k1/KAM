"""TimeQA relation questions with the release interval labels."""
import re
from urllib.parse import unquote

YEARS = re.compile(r"(?<!\d)(?:1\d{3}|20\d{2})(?!\d)")
YEAR = re.compile(r"\d{4}")


def time_endpoints(bounds):
    return tuple(int(YEAR.search(q)[0]) for q in bounds)


def question(path, relation, bounds, templates):
    subject = unquote(path.split("/wiki/", 1)[-1]).replace("_", " ")
    base = templates[relation]["template"][0]
    lo, hi = bounds
    slot = f"in {lo}" if lo == hi else f"from {lo} to {hi}"
    if "$4" in base:
        return base.replace("$1",subject).replace("$4",slot)
    if "$2" in base and lo == hi:
        return base.replace("$1",subject).replace("$2",slot)
    role = templates[relation]["meaning"]
    return f"What was the {role} of {subject} {slot}?"
