"""Read only archived mirrored roster metadata and count opaque represented token positions."""

from collections import Counter
import json
import re

import numpy as np


ATOM = re.compile(rb'\s*(?:"(?:[^"\\]|\\.)*"|[{}\[\],:]|true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)')
TOKEN_IDS = re.compile(rb'\s*\[\s*((?:(?:0|[1-9][0-9]*)(?:\s*,\s*(?:0|[1-9][0-9]*))*)?)\s*\]')
META = {"id", "cohort", "expected", "ids"}
STRATA = ("linked", "unlinked")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Cursor:
    """Walk authenticated JSON syntax without decoding excluded values."""

    def __init__(self, raw):
        self.raw = raw
        self.position = 0

    def atom(self):
        found = ATOM.match(self.raw, self.position)
        require(found is not None, "invalid archived input syntax")
        self.position = found.end()
        return found.group().lstrip()

    def want(self, token):
        require(self.atom() == token, "the archived input roster structure differs")

    def string(self, token):
        require(token.startswith(b'"'), "the archived input roster key must be a string")
        return json.loads(token)

    def width(self):
        match = TOKEN_IDS.match(self.raw, self.position)
        require(match is not None, "the archived input positions are not integer token lists")
        self.position = match.end()
        start, stop = match.span(1)
        return 1 + self.raw.count(b",", start, stop) if stop > start else 0

    def skip(self):
        first = self.atom()
        closers = {b"{": b"}", b"[": b"]"}
        pending = [closers[first]] if first in closers else []
        while pending:
            token = self.atom()
            if token in closers:
                pending.append(closers[token])
            elif token in (b"}", b"]"):
                require(token == pending.pop(), "unbalanced excluded archived field")

    def object(self, parse):
        self.want(b"{")
        key = self.atom()
        seen = set()
        if key == b"}":
            return seen
        while True:
            name = self.string(key)
            require(name not in seen, "duplicate archived input field")
            seen.add(name)
            self.want(b":")
            parse(name)
            terminal = self.atom()
            if terminal == b"}":
                return seen
            require(terminal == b",", "invalid archived roster object delimiter")
            key = self.atom()


def retrieval(cursor):
    rows = []
    cursor.want(b"[")
    while True:
        row = {}

        def read(name):
            require(name in META, "unknown field in the frozen retrieval roster")
            if name == "ids":
                row["width"] = cursor.width()
            elif name == "expected":
                word = cursor.atom()
                require(word in (b"0", b"1"), "frozen retrieval mirror is invalid")
                row[name] = int(word)
            else:
                row[name] = cursor.string(cursor.atom())

        require(cursor.object(read) == META, "incomplete archived roster metadata")
        rows.append(row)
        terminal = cursor.atom()
        if terminal == b"]":
            return rows
        require(terminal == b",", "the frozen retrieval roster entries differ")


def roster(raw, *, per_cohort=96):
    cursor = Cursor(raw)
    rows = None

    def read(name):
        nonlocal rows
        if name == "retrieval":
            rows = retrieval(cursor)
        else:
            cursor.skip()

    cursor.object(read)
    require(not raw[cursor.position:].strip() and type(rows) is list and len(rows) == 4 * per_cohort,
            "wrong frozen retrieval roster size")
    grouped, labels = {}, {}
    widths = []
    for ordinal, row in enumerate(rows):
        identity, cohort, order, width = (row[key] for key in ("id", "cohort", "expected", "width"))
        require(type(identity) is str and bool(identity) and cohort in STRATA and 4 <= width < 32768,
                "archived identifier, cohort, or native width is out of scope")
        seen = grouped.setdefault(identity, {})
        require(order not in seen and labels.setdefault(identity, cohort) == cohort,
                "mirrored family order or cohort differs")
        seen[order] = ordinal
        widths.append(width)
    require(all(set(presentations) == {0, 1} for presentations in grouped.values())
            and Counter(labels.values()) == dict.fromkeys(STRATA, per_cohort), "the exact two-order family roster differs")
    pairs = np.asarray([[presentations[0], presentations[1]] for presentations in grouped.values()], dtype=np.int64)
    return pairs, np.asarray([STRATA.index(value) for value in labels.values()], dtype=np.uint8), widths
