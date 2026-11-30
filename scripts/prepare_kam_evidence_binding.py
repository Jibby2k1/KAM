#!/usr/bin/env python3
"""Freeze disjoint HotpotQA binding quartets and fixed-pair MuSiQue transfer."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from itertools import product
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from audit_kam_natural_data import digest, stable, words
from kam_math_kl_protocol import write_json
from prepare_kam_musique_endpoint_pairs import candidate as musique_candidate, compatible as musique_compatible
from prepare_kam_native_musique import MEMBERS

PROTOCOL = "kam-evidence-binding-v1"
WIDTH = 256
IDENTIFIER = re.compile(rb"(?<![a-f0-9])(?:[a-f0-9]{24}|[a-f0-9]{32})(?![a-f0-9])|[234]hop__[0-9_]+")
TARGET = {"train": 768, "validation": 160, "test": 512}
MINIMUM = {"train": 512, "validation": 100, "test": 400}
NATIVE_TARGET = 128
NATIVE_MINIMUM = (80, 25)


@dataclass(frozen=True)
class Template:
    key: str
    note: str
    request: str
    roles: tuple


def templates():
    frames = {
        "train": (
            ("{a} handles the {x} file. {b} handles the {y} file.", "Find the evidence for the {r} file."),
            ("The investigator for {x} is {a}. The investigator for {y} is {b}.", "Which passage documents the investigator for {r}?"),
            ("{a} is the {x} lead, and {b} is the {y} lead.", "Identify the passage for the {r} lead."),
            ("{a} acts as the {x} contact; {b} acts as the {y} contact.", "Show the evidence about the {r} contact."),
        ),
        "validation": (
            ("Assignment sheet: {a} ({x}); {b} ({y}).", "Read the passage for the assignment named {r}."),
            ("The labels for {a} and {b} are {x} and {y}, in that order.", "Return the passage tagged {r}."),
            ("{a} is listed under {x}, whereas {b} is listed under {y}.", "What evidence corresponds to the listing under {r}?"),
        ),
        "test": (
            ("Among the entries listed, {a} is the one recorded as {x}, while the other, {b}, is recorded as {y}.",
             "Look up the passage corresponding to the entry recorded as {r}."),
            ("Directory entry\nEntity: {a}\nTrack: {x}\nEntity: {b}\nTrack: {y}",
             "Find the passage belonging to the entry on the {r} track."),
            ("Assign the label following each name: {a} → {x}; {b} → {y}.",
             "Which passage applies when the indicated label is {r}?"),
            ("Treat {a} as the representative of {x} and refer to {b} whenever you see {y}.",
             "I am looking for the source passage associated with {r}."),
        ),
    }
    terms = {
        "train": (("red", "blue"), ("north", "south"), ("amber", "cobalt"), ("oak", "pine"), ("gold", "silver"), ("alto", "bass")),
        "validation": (("copper", "quartz"), ("harbor", "hill")),
        "test": (("coral", "slate"), ("meadow", "ridge"), ("maple", "cedar")),
    }
    return {split: tuple(Template(f"{split}-{i+1}-{j+1}", *frame, pair)
                         for (i, frame), (j, pair) in product(enumerate(options), enumerate(terms[split])))
            for split, options in frames.items()}


def normal(text):
    return " ".join(words(text))


def contains(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {text} "


def title_aliases(title):
    simplified = re.sub(r"\s*\([^()]+\)\s*$", "", title)
    return {s for t in (title, simplified) if (s := normal(t))}


def dataset(paths, columns=None):
    import pyarrow.parquet as pq

    for path in paths:
        file = pq.ParquetFile(path)
        legacy = "_id" in file.schema_arrow.names
        fields = ["_id" if legacy and k == "id" else k for k in columns] if columns is not None else None
        for batch in file.iter_batches(batch_size=384, columns=fields):
            for row in batch.to_pylist():
                if legacy:
                    row["id"] = row.pop("_id")
                    for field, names in (("supporting_facts", ("title", "sent_id")), ("context", ("title", "sentences"))):
                        if field in row:
                            pairs = json.loads(row[field])
                            row[field] = {name: [pair[index] for pair in pairs] for index, name in enumerate(names)}
                    if "evidences" in row:
                        row["evidences"] = json.loads(row["evidences"])
                yield row


def prior_ids(results, output):
    result = set()
    for p in results.rglob("*"):
        if not p.is_file() or p.suffix not in {".json", ".jsonl", ".csv", ".tsv", ".txt", ".gz"}:
            continue
        load = gzip.open if p.suffix == ".gz" else open
        with load(p, "rb") as handle:
            for line in handle:
                result.update(x.group().decode() for x in IDENTIFIER.finditer(line))
    output.write_text("\n".join(sorted(result)) + "\n")


def tokens(codec, role, text):
    return codec.encode(f"{role}: {text}").ids


def endpoint(row, codec, allowed=("bridge",)):
    if row["type"] not in allowed:
        return None
    support = defaultdict(list)
    for title, i in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True):
        support[title].append(i)
    if len(support) != 2:
        return None
    docs = dict(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
    answer = normal(row["answer"])
    if len(answer) < 2 or answer in {"yes", "no"}:
        return None
    matching = [(title, i) for title, indices in support.items() for i in indices
                if title in docs and 0 <= i < len(docs[title]) and contains(normal(docs[title][i]), answer)]
    if len({title for title, _ in matching}) != 1:
        return None
    title, at = min(matching, key=lambda pair: pair[1])
    aliases = title_aliases(title)
    if not aliases or not any(len(t.split()) >= 2 for t in aliases) or contains(normal(title), answer):
        return None
    name = " ".join(title.replace("_", " ").split())
    if len(tokens(codec, "query", name)) > 22:
        return None
    sentences = docs[title]

    def passage(low, high):
        return name + ". " + " ".join(x.strip() for x in sentences[low:high])

    low, high = at, at + 1
    if len(tokens(codec, "passage", passage(low, high))) > WIDTH:
        return None
    for offset in range(1, 3):
        if at - offset == low - 1 and low and len(tokens(codec, "passage", passage(low - 1, high))) <= WIDTH:
            low -= 1
        if at + offset == high and high < len(sentences) and len(tokens(codec, "passage", passage(low, high + 1))) <= WIDTH:
            high += 1
    return {"id": row["id"], "question": row["question"], "answer": row["answer"], "title": title, "name": name,
            "aliases": sorted(aliases), "passage": passage(low, high), "sentences": [low, high], "answer_sentence": at}


def plain_position(text, surface):
    words_ = text.casefold()
    positions = list(re.finditer(r"(?<!\w)" + re.escape(surface.casefold()) + r"(?!\w)", words_))
    return [m.start() for m in positions]


def quartet(codec, left, right, family):
    if set(left["aliases"]) & set(right["aliases"]):
        return None
    if normal(left["question"]) == normal(right["question"]) or normal(left["answer"]) == normal(right["answer"]):
        return None
    if any(contains(normal(a["passage"]), term) for a, b in ((left, right), (right, left))
           for term in {*b["aliases"], normal(b["answer"])}):
        return None
    group = stable(f"{PROTOCOL}:{left['id']}:{right['id']}:{family.key}")
    orientation = int(group[:8], 16)
    entities = [left, right]
    note_first = bool((orientation >> 1) & 1)
    requests = [family.request.format(r=role) for role in family.roles]
    note_order = [1, 0] if (orientation >> 2) & 1 else [0, 1]
    notes = [family.note.format(a=entities[note_order[0]]["name"], b=entities[note_order[1]]["name"],
                               x=family.roles[assignment ^ note_order[0]], y=family.roles[assignment ^ note_order[1]])
             for assignment in range(2)]
    note_locations = [[plain_position(note, a["name"]) for a in entities] for note in notes]
    if not all(len(point) == 1 for view in note_locations for point in view):
        return None
    if any(sorted(view, key=lambda item: item[0]) != [view[i] for i in note_order] for view in note_locations):
        return None
    if any(len(plain_position(note, name)) != 1 for note in notes for name in family.roles):
        return None
    if any(contains(normal(note), normal(r["answer"])) for r in entities for note in notes):
        return None
    keys = entities if orientation & 1 else entities[::-1]
    left_slot = keys.index(left)
    views = []
    for choice, assignment in product(range(2), repeat=2):
        request, note = requests[choice], notes[assignment]
        ordered = (note, request) if note_first else (request, note)
        query = "\n".join(ordered)
        if len(tokens(codec, "query", query)) > WIDTH or len(plain_position(request, family.roles[choice])) != 1:
            return None
        views.append({"request": request, "note": note, "query": query,
                      "gold": left_slot ^ choice ^ assignment, "role": choice, "assignment": assignment})
    if any(len(tokens(codec, "query", views[i]["query"])) != len(tokens(codec, "query", views[i+1]["query"]))
           for i in (0, 2)):
        return None
    assert views[0]["gold"] == views[3]["gold"] and views[1]["gold"] == views[2]["gold"] != views[0]["gold"]
    assert len({v["query"] for v in views}) == 4
    return {"id": group, "family": family.key, "keys": keys, "views": views}


def allocate(codec, pool, families, target, used):
    bins = Counter()
    ranked = sorted(pool, key=lambda item: stable(PROTOCOL + item["id"]))
    records = []
    for first, a in enumerate(ranked):
        if len(records) == target:
            break
        identities_a = set(a["aliases"]) | {a["id"], normal(a["question"])}
        if used & identities_a:
            continue
        family = families[len(records) % len(families)]
        for b in ranked[first + 1:first + 73]:
            identities_b = set(b["aliases"]) | {b["id"], normal(b["question"])}
            if used & identities_b or identities_a & identities_b:
                bins["unavailable_partner"] += 1
                continue
            pair = quartet(codec, a, b, family)
            if pair is None:
                bins["incompatible_pair"] += 1
                continue
            records.append(pair)
            used.update(identities_a | identities_b)
            break
    return records, bins


def native_candidates(source, reservations, codec, used):
    by_split = {}
    eligible = Counter()
    with ZipFile(source) as archive:
        for split in ("dev", "train"):
            groups = defaultdict(list)
            with archive.open(MEMBERS[split]) as lines:
                for line in lines:
                    raw = json.loads(line)
                    if raw["id"] in reservations or not raw["id"].startswith("2hop__"):
                        continue
                    result = musique_candidate(raw)
                    if result is None or result["hops"] != 2:
                        continue
                    identities = set().union(*(title_aliases(p["title"]) for p in result["evidence"]))
                    identities |= {normal(result["question"]), normal(result["anchor"]), result["id"]}
                    if used & identities:
                        continue
                    result["bindings"] = sorted(identities)
                    groups[result["family"]].append(result)
                    eligible[split] += 1
            by_split[split] = groups
    output = []
    for split, groups in by_split.items():
        for family, bank in sorted(groups.items(), key=lambda r: stable(r[0])):
            options = sorted(bank, key=lambda r: stable(PROTOCOL + r["id"]))
            for i, a in enumerate(options):
                aid = set(a["bindings"])
                if used & aid:
                    continue
                for b in options[i+1:]:
                    bid = set(b["bindings"])
                    if used & bid or aid & bid or not musique_compatible(a, b):
                        continue
                    request = "Use the earlier passage to identify the entity. " + family.replace("<entity>", "that entity") + "?"
                    members = [a,b]
                    ident = stable(PROTOCOL + a["id"] + b["id"])
                    order = members if int(ident[0], 16) & 1 else members[::-1]
                    keys = [r["evidence"][-1]["title"] + ". " + r["evidence"][-1]["body"] for r in order]
                    views = []
                    for r in members:
                        preceding = r["evidence"][0]
                        note = preceding["title"] + ". " + preceding["body"]
                        views.append({"request": request, "note": note, "query": request + "\n" + note, "gold": order.index(r)})
                    if any(len(tokens(codec, "passage", doc)) > WIDTH for doc in keys) or any(
                            len(tokens(codec, "query", row["query"])) > WIDTH for row in views):
                        continue
                    used.update(aid | bid)
                    output.append({"id": ident, "family": stable(family), "source": split, "members": members, "passages": keys, "views": views})
                    break
                if len(output) >= NATIVE_TARGET:
                    return output, eligible
    return output, eligible


def panel_digest(codec, rows):
    groups = []
    for row in rows:
        passages = row["passages"] if "passages" in row else [key["passage"] for key in row["keys"]]
        values = [tokens(codec, "query", v["query"]) for v in row["views"]]
        values.extend(tokens(codec, "passage", x) for x in passages)
        groups.append(stable(json.dumps(values, separators=(",", ":"))))
    return {"group_ids": [row["id"] for row in rows], "families": Counter(row["family"] for row in rows),
            "pair_count": len(rows), "group_token_sha256": groups}


def reserve_musique_titles(source, reservations):
    blocked = set()
    with ZipFile(source) as archive:
        for member in MEMBERS.values():
            with archive.open(member) as lines:
                for line in lines:
                    raw = json.loads(line)
                    if raw["id"] in reservations:
                        blocked.add(normal(raw["question"]))
                        for paragraph in raw["paragraphs"]:
                            if paragraph["is_supporting"]:
                                blocked.update(title_aliases(paragraph["title"]))
    return blocked


def synthetic_gate():
    answers = {(u, v): u * v for u, v in product((-1, 1), repeat=2)}
    best = max(sum(y * (bias + a * u + b * v) > 0 for (u, v), y in answers.items())
               for bias, a, b in product(range(-3, 4), repeat=3))
    psi = lambda t: t * math.tanh(t / 2)
    nonlinear = sum(y * (psi(u + v) - psi(u - v)) > 0 for (u, v), y in answers.items())
    assert best == 3 and nonlinear == 4
    return {"affine_integer_grid_best": best, "four_silu_units": nonlinear}


def freeze(args):
    from tokenizers import Tokenizer

    codec = Tokenizer.from_file(str(args.tokenizer))
    pilot = json.loads(args.pilot.read_text())
    assert digest(args.tokenizer) == pilot["encoder_files"]["tokenizer.json"]
    reservations = set(args.reserved.read_text().split())
    pilot_used = {row["id"] for row in pilot["pilot_reservations"]}
    pilot_aliases = set().union(*(title_aliases(row["endpoint_title"]) for row in pilot["pilot_reservations"]))
    assert len(pilot_used) == 192
    previous_musique = reserve_musique_titles(args.musique, reservations)
    used = pilot_aliases | pilot_used | previous_musique
    bank_inputs = {"train": args.train, "dev": args.dev}
    sources = defaultdict(list)
    counters = defaultdict(Counter)
    prior_support, prior_text = set(), set()
    for split, paths in bank_inputs.items():
        for row in dataset(paths):
            if row["id"] in reservations:
                counters[split]["reserved_id"] += 1
                prior_text.add(normal(row["question"]))
                prior_support.update(set().union(*(title_aliases(s) for s in row["supporting_facts"]["title"])))
                continue
            counters[split]["unreserved_rows"] += 1
            result = endpoint(row, codec)
            if result is not None:
                sources[split].append(result)
                counters[split]["eligible_before_prior_alias_filter"] += 1
    used.update(prior_support | prior_text)
    families = templates()
    assert {key: len(rows) for key, rows in families.items()} == {"train": 24, "validation": 6, "test": 12}
    data, panel_names = {}, ("test", "validation", "train")
    for split in panel_names:
        source = "dev" if split == "test" else "train"
        selected, counts = allocate(codec, sources[source], families[split], TARGET[split], used)
        data[split] = selected
        counters[split].update(counts)
        counters[split]["final_groups"] = len(selected)
    natural, native_supply = native_candidates(args.musique, reservations, codec, used)
    data["native"] = natural
    audit = sorted((x for rows in data.values() for x in rows), key=lambda r: stable(PROTOCOL+":audit:"+r["id"]))[:40]
    assert len(audit) == 40
    args.output.mkdir(parents=True, exist_ok=True)
    hashes, panels = {}, {}
    for split, rows in data.items():
        path = args.output / f"{split}.json"
        write_json(path, rows)
        hashes[split] = digest(path)
        panels[split] = panel_digest(codec, rows)
    write_json(args.output / "selected-audit-cases.json", audit)
    write_json(args.output / "binding-manifest.json", {"protocol": PROTOCOL,
        "source_hotpotqa": {s: [digest(p) for p in paths] for s, paths in bank_inputs.items()},
        "source_musique": digest(args.musique), "reservations_sha256": digest(args.reserved),
        "reserved_hotpot_support_aliases": len(prior_support), "reserved_hotpot_wordings": len(prior_text),
        "reserved_musique_support_aliases_and_wordings": len(previous_musique),
        "pilot_sha256": digest(args.pilot), "pilot_titles_and_ids": len(pilot_used),
        "encoder": {"revision": pilot["encoder_revision"], "files": pilot["encoder_files"], "token_limit": WIDTH},
        "panel_sha256": hashes, "panels": panels, "build_counts": counters, "eligible_native": native_supply,
        "cpu_synthetic_gate": synthetic_gate(), "audit_sha256": digest(args.output / "selected-audit-cases.json"),
        "native_passes_size": len(natural) >= NATIVE_MINIMUM[0] and len(panels["native"]["families"]) >= NATIVE_MINIMUM[1],
        "controlled_passes_size": all(len(data[p]) >= MINIMUM[p] and len(panels[p]["families"]) == len(families[p])
                                      for p in panel_names)})
    print({split: (len(data[split]), len(panels[split]["families"])) for split in data})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    extract = actions.add_parser("reserve")
    extract.add_argument("repository_results", type=Path)
    extract.add_argument("output", type=Path)
    prepare = actions.add_parser("freeze")
    for name in ("musique", "reserved", "pilot", "tokenizer", "output"):
        prepare.add_argument("--" + name, type=Path, required=True)
    for dataset_ in ("train", "dev"):
        prepare.add_argument("--" + dataset_, action="append", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "reserve":
        prior_ids(args.repository_results, args.output)
    else:
        freeze(args)
