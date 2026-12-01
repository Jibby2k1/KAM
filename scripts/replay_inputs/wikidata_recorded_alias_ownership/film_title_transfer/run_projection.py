"""Run the unchanged film roster with Wikibase's documented empty-map encoding."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse

import scout_films

HERE = Path(__file__).resolve().parent
project = __import__("project")
seen_empty_fields = Counter()


def projection(entity):
    assert entity.get("type", "item") == "item"
    fields = {}
    for key, default in (("labels", {}), ("aliases", [])):
        field = entity.get(key, {})
        if field == []:
            seen_empty_fields[key] += 1
            field = {}
        assert isinstance(field, dict)
        value = field.get("en", default)
        assert isinstance(value, type(default))
        fields[key] = {"en": value}
    return fields


def main(work):
    original = project.projection
    assert projection({"labels": [], "aliases": {}}) == original({})
    assert projection({"labels": {}, "aliases": []}) == original({})
    assert projection({"labels": {"en": {"value": "test"}}, "aliases": {"en": [{"value": "a"}]}}) == original(
        {"labels": {"en": {"value": "test"}}, "aliases": {"en": [{"value": "a"}]}}
    )
    try:
        projection({"aliases": ["unexpected"]})
    except AssertionError:
        pass
    else:
        raise AssertionError("An unexpected nonempty language array was accepted")
    seen_empty_fields.clear()
    project.projection = projection
    scout_films.score(scout_films.raw(HERE / "protocol.json"), work)
    inputs = [Path(__file__), HERE / "scout_films.py", HERE / "protocol.json", Path(project.__file__),
              work / "history-receipt.json", work / "lineage-receipt.json", work / "aggregate.json"]
    scout_films.save(work / "projection-schema-receipt.json", {
        "rule": "Only the exact empty JSON array is interpreted as an empty labels or aliases language map.",
        "reference": "https://www.mediawiki.org/wiki/Wikibase/API/en",
        "preserved": "Frozen groups, cutoff choices, revision pins, disjoint control rule and promotion threshold.",
        "covering_two_api_projections": dict(seen_empty_fields),
        "hashes": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    main(parser.parse_args().work)
