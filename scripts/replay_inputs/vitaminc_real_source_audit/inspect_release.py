"""Count-only schema inspection of the official locked VitaminC release."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
from zipfile import ZipFile

CAPS = {"vitaminc_real": 2 * 2**20, "vitaminc": 24 * 2**20, "vitaminc_flagging": 52 * 2**20}
MAX_MEMBER = 64 * 2**20
LABELS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "NEI", "SUP", "REF", "factual", "non-factual", "non_factual"}
PHASES = ("dev", "test")


def chosen_members(archive_path, release, phases=PHASES):
    if archive_path.stat().st_size > CAPS[release]:
        raise ValueError("transport cap exceeded")
    with ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if len({entry.filename for entry in entries}) != len(entries):
            raise ValueError("duplicate archive member")
        for phase in phases:
            name = f"{release}/{phase}.jsonl"
            if name not in archive.namelist():
                continue
            entry = archive.getinfo(name)
            if entry.flag_bits & 1 or entry.file_size > MAX_MEMBER:
                raise ValueError("selected member size or encryption gate failed")
            yield phase, name, archive.read(entry)


def row_parts(payload):
    for raw in payload.splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("invalid JSONL row") from None
        if not isinstance(row, dict):
            raise ValueError("JSONL row is not an object")
        yield row


def type_shape(value):
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        subtype_counts = Counter(type(v).__name__ for v in value)
        return "list[" + ",".join(sorted(subtype_counts)) + "]"
    return type(value).__name__


def shape(payload):
    fields = defaultdict(Counter)
    nested = defaultdict(Counter)
    labels = Counter()
    id_shapes = defaultdict(Counter)
    counts = Counter()
    for row in row_parts(payload):
        counts["rows"] += 1
        for key, value in row.items():
            fields[key][type_shape(value)] += 1
            if isinstance(value, dict):
                for k, v in value.items():
                    if re.fullmatch("[a-z][a-z0-9_]{0,39}", str(k)):
                        nested[key][str(k) + "/" + type_shape(v)] += 1
            if key in {"unique_id", "id", "metadata", "group", "revision", "page_id", "revision_id"} and isinstance(value, str):
                code = re.sub("[0-9]+", "D", value)
                code = re.sub("[^A-Z0-9_.,:/-]+", "a", code, flags=re.I)
                code = re.sub("[a-z]+", "a", code, flags=0)
                code = re.sub("[A-CE-Z]+", "A", code)
                id_shapes[key][code[:45]] += 1
        label = row.get("gold_label", row.get("label"))
        labels[label if label in LABELS else f"other/{type(label).__name__}"] += 1
    return {
        "rows": counts["rows"],
        "field_types": dict(fields),
        "nested_field_frequency": {k: {x: n for x, n in c.items() if n >= 10} for k, c in nested.items()},
        "label_counts": labels,
        "opaque_string_shape_counts": {k: {x: n for x, n in c.items() if n >= 10} for k, c in id_shapes.items()},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("release", choices=tuple(CAPS))
    parser.add_argument("--phase", choices=PHASES)
    args = parser.parse_args()
    report = {}
    for phase, name, raw in chosen_members(args.archive, args.release, (args.phase,) if args.phase else PHASES):
        report[phase] = {"member": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest(), **shape(raw)}
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
