#!/usr/bin/env python3
"""Exercise a deliberately small literal-link grammar on generated fixtures only."""

import re
import unicodedata


HEADING = re.compile(r"== ([A-Za-z ]+) ==")
BULLET = re.compile(r"\* \[\[([^\[\]|{}:#<>&]+)(?:\|([^\[\]|{}<>]+))?\]\]")
EXCLUDED_SECTIONS = {"see also", "references", "external links"}


def literal_key(text):
    title = " ".join(unicodedata.normalize("NFC", text).replace("_", " ").split())
    if not title or not all(c.isalnum() or c in " .-(),'" for c in title):
        raise ValueError("unsupported literal target")
    return title


def parse_generated_source(text):
    keys = set()
    skip = False
    for raw in text.splitlines():
        line = raw.rstrip(" \t")
        if not line.strip():
            continue
        heading = HEADING.fullmatch(line)
        if heading:
            name = " ".join(heading[1].casefold().split())
            if name != "meanings" and name not in EXCLUDED_SECTIONS:
                raise ValueError("unresolved section")
            skip = name in EXCLUDED_SECTIONS
            continue
        if skip:
            continue
        item = BULLET.fullmatch(line)
        if item is None:
            raise ValueError("unresolved membership syntax")
        keys.add(literal_key(item[1]))
    return keys


def classified_pairs(old, new):
    try:
        left, right = parse_generated_source(old), parse_generated_source(new)
    except ValueError:
        return None
    return {key:(key in left, key in right) for key in sorted(left|right)}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("active fixture assertions are required")
    old = "== Meanings ==\n* [[Fixture Copper|first wording]]\n* [[Fixture_Cobalt]]\n== See also ==\n* [[Fixture Orange]]"
    new = "== Meanings ==\n* [[Fixture Cobalt|second wording]]\n* [[Fixture Silver]]\n== References ==\n* [[Fixture Indigo]]"
    expected = {"Fixture Copper":(True,False), "Fixture Cobalt":(True,True), "Fixture Silver":(False,True)}
    assert classified_pairs(old,new) == expected
    assert classified_pairs(old,old.replace("first wording","different display")) == {
        "Fixture Copper":(True,True), "Fixture Cobalt":(True,True)}
    assert classified_pairs("* [[Fixture Cafe\u0301]]", "* [[Fixture Café]]") == {"Fixture Café":(True,True)}
    unresolved = ("#REDIRECT [[Fixture Copper]]", "** [[Fixture Copper]]", "* [[Fixture Copper#Anchor]]",
                  "* [[Category:Fixture Copper]]", "{{generated-template|Fixture Copper}}",
                  "<!-- * [[Fixture Copper]] -->", "* [[Fixture Bronze]] [[Fixture Copper]]",
                  " * [[Fixture Copper]]", "== Unregistered ==\n* [[Fixture Copper]]")
    for invalid in unresolved:
        assert classified_pairs(old,invalid) is None
    print("Three generated membership pairs and nine unresolved markup controls passed.")
