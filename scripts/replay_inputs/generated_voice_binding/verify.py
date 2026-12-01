"""Independent exact text parser and qualification. This script never imports the generator."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import re

LOCK = "5fab29e0f5efef7a800df3815acfc8de2a56a16809c83e854bed747d0f215922"
EXPECTED_UNITS = {"train": 96, "development": 32, "transfer": 48}
FACTORS = ("voice", "role", "layout", "length", "noise")
KEY = re.compile(r"E[0-9A-F]{12}")


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_protocol():
    raw = Path(__file__).with_name("protocol.json").read_bytes()
    check(sha(raw) == LOCK, "fixed qualification protocol changed")
    return json.loads(raw)


def disjoint_vocab(spec):
    pools = {}
    for label, roster in spec["splits"].items():
        names = roster["names"]
        check(len(names) == len(set(names)) and all(re.fullmatch(r"[A-Z][a-z]+", name) for name in names),
              "duplicate roster person name or inconsistent token form")
        forms = [{v[i] for v in roster["verbs"]} for i in range(3)]
        check(all(len(group) == len(roster["verbs"]) for group in forms), "ambiguous split-local verb form")
        pools[label] = {"names": set(names), "verbs": set.union(*forms),
                        "templates": {name for name, _, _ in roster["templates"]},
                        "frame_parts": {part for _, a, b in roster["templates"] for part in (a, b)}}
    for a, b in itertools.combinations(pools.values(), 2):
        check(all(a[field].isdisjoint(b[field]) for field in a), "vocabulary or outer frame crossed a split")
    return {key: {field: len(tokens) for field, tokens in val.items()} for key, val in pools.items()}


@dataclass(frozen=True)
class Entry:
    key: str
    template: str
    verb: str
    voice: str
    actor: str
    other: str


def parse_entry(line, roster):
    header, raw = line.split(" | ", 1)
    code = header.removeprefix("Entry ")
    check(KEY.fullmatch(code) is not None and header == f"Entry {code}", "invalid document entry boundary")
    matches = []
    for name, prefix, suffix in roster["templates"]:
        start, end = prefix + " ", " " + suffix
        if raw.startswith(start) and raw.endswith(end):
            matches.append((name, raw[len(start):-len(end)].split(" ")))
    check(len(matches) == 1, "entry does not match exactly one permitted outer frame")
    template, words = matches[0]
    if len(words) == 3:
        actor, form, other = words
        slot, voice = 1, "active"
    elif len(words) == 5 and words[1] == "was" and words[3] == "by":
        other, _, form, _, actor = words
        slot, voice = 2, "by_passive"
    else:
        raise ValueError("entry has no unique transitive voice parse")
    verbs = [word[0] for word in roster["verbs"] if word[slot] == form]
    check(len(verbs) == 1 and actor != other and {actor, other} <= set(roster["names"]), "unlicensed or ambiguous predicate or role")
    return Entry(code, template, verbs[0], voice, actor, other)


def parse_readable(row, spec, roster):
    check(set(row) == {"id", "question", "context", "choices"}, "unexpected producer or answer metadata in reader")
    check(re.fullmatch(r"[0-9a-f]{64}", row["id"]) is not None, "invalid anonymous presentation key")
    matches = []
    for role, template in spec["grammar"]["queries"].items():
        prefix, suffix = template.split("{event}")
        if row["question"].startswith(prefix) and row["question"].endswith(suffix):
            code = row["question"][len(prefix):-len(suffix)]
            if KEY.fullmatch(code) is not None:
                matches.append((role, code))
    check(len(matches) == 1, "question has no unique referenced event")
    role, key = matches[0]
    entries = [parse_entry(line, roster) for line in row["context"].split("\n")]
    check(len({entry.key for entry in entries}) == len(entries), "ambiguous repeated entry identity")
    target = [entry for entry in entries if entry.key == key]
    check(len(target) == 1, "referenced event is missing or repeated")
    target, = target
    choices = row["choices"]
    check(len(choices) == 2 and set(choices) == {target.actor, target.other}, "candidate options are not the two named target arguments")
    selected = target.actor if role == "actor" else target.other
    layout = "actor_first" if choices[0] == target.actor else "other_first"
    pointer = next(i for i, item in enumerate(entries) if item.key == key)
    return role, target, choices.index(selected), layout, pointer, [e for e in entries if e.key != key]


def check_truth(row, truth, phase, spec, roster):
    role, target, slot, layout, index, fillers = parse_readable(row, spec, roster)
    check(row["id"] == truth["id"] and truth["split"] == phase, "reader joined a different split or label row")
    check((role, target.key, target.template, target.verb, target.voice, slot, layout) ==
          (truth["role"], truth["event"], truth["template"], truth["verb"], truth["voice"], truth["correct_slot"], truth["layout"]),
          "independent grammar and gold truth disagree")
    length = truth["length"]
    check(len(fillers) == spec["factorial"]["lengths"][length], "rendered context length disagrees with fixed grammar")
    ordinal = truth["ordinal"]
    check(index == spec["factorial"]["target_insertion_from_unit_ordinal_mod_3"][length][ordinal % 3],
          "target placement drift from fixed source unit")
    for j, entry in enumerate(fillers):
        check(entry.verb == target.verb and entry.template == target.template and
              entry.voice == ("active" if (j + ordinal) % 2 == 0 else "by_passive"),
              "filler verb, frame, or independently fixed voice drift")
        if truth["noise"] == "same_names_reversed_roles":
            check((entry.actor, entry.other) == (target.other, target.actor), "target-role conflict geometry mismatch")
        elif truth["noise"] == "neutral_other_names":
            check({entry.actor, entry.other}.isdisjoint({target.actor, target.other}), "neutral filler mentions target names")
        else:
            raise ValueError("unknown noise condition")
    return target, tuple(fillers), slot


def load_rows(dir_, manifest, name):
    raw = (dir_ / name).read_bytes()
    meta = manifest["files"][name]
    check(sha(raw) == meta["sha256"] and len(raw) == meta["bytes"], "frozen generated file digest mismatch")
    rows = raw.splitlines()
    check(len(rows) == meta["rows"], "frozen count mismatch")
    out = {}
    for line in rows:
        obj = json.loads(line)
        check(obj["id"] not in out, "duplicate presentation key")
        out[obj["id"]] = obj
    return out


def certify_split(phase, spec, roster, reader, gold):
    check(reader.keys() == gold.keys(), "reader/truth file keys differ")
    groups = defaultdict(dict)
    counters = Counter()
    for row_id, row in reader.items():
        truth = gold[row_id]
        pack = check_truth(row, truth, phase, spec, roster)
        dims = tuple(truth[factor] for factor in FACTORS)
        unit = groups[truth["unit_id"]]
        check(dims not in unit, "duplicated cell in source tile")
        unit[dims] = (truth, row, *pack)
        counters[f"slot-{pack[2]}"] += 1
        counters[f"context-{truth['length']}-whitespace-words"] += len(row["context"].split())
    fac = spec["factorial"]
    domains = (fac["target_voices"], fac["roles"], fac["layouts"], tuple(fac["lengths"]), fac["noise"])
    expected = set(itertools.product(*domains))
    entry_pool, simple_counts, unit_ordinals = set(), Counter(), set()
    for unit in groups.values():
        check(set(unit) == expected, "shape is not the required balanced factorial")
        ordinals = {data[0]["ordinal"] for data in unit.values()}
        check(len(ordinals) == 1 and unit_ordinals.isdisjoint(ordinals), "source tile ordinal not unique")
        unit_ordinals.update(ordinals)
        targets = {(lesson.key, lesson.actor, lesson.other, lesson.verb, lesson.template) for _, _, lesson, _, _ in unit.values()}
        check(len(targets) == 1, "voice, query, or noise changed the selected event truth")
        key, _, _, verb, frame = next(iter(targets))
        lineage = {key} | {entry.key for _, _, _, fillers, _ in unit.values() for entry in fillers}
        check(len(lineage) == 9 and not entry_pool & lineage, "inter-unit event key alias or short/long mismatch")
        entry_pool.update(lineage)
        simple_counts[verb, frame] += 1
        for voice, length, noise in itertools.product(domains[0], domains[3], domains[4]):
            same = [unit[(voice, role, layout, length, noise)] for role, layout in itertools.product(domains[1], domains[2])]
            check(len({row["context"] for _, row, _, _, _ in same}) == 1, "query or slot alters the same context")
            check({(data[0]["role"], data[0]["layout"], data[-1]) for data in same} ==
                  {("actor", "actor_first", 0), ("actor", "other_first", 1), ("other", "actor_first", 1), ("other", "other_first", 0)},
                  "complement and mirrored layout parity failed")
        for voice in domains[0]:
            sample = {(length, noise): unit[(voice, "actor", "actor_first", length, noise)] for length, noise in itertools.product(domains[3], domains[4])}
            for noise in domains[4]:
                check(sample["short", noise][3] == sample["long", noise][3][:2], "long context does not extend the same filler roster")
            for length in domains[3]:
                n, h = (sample[length, mode] for mode in domains[4])
                check(len(n[1]["context"].split()) == len(h[1]["context"].split()), "noise effects confounded with whitespace length")
                check([entry.key for entry in n[3]] == [entry.key for entry in h[3]], "noise changed filler identities")
                check(len({(entry.actor, entry.other) for entry in n[3]}) == 1, "neutral filler pair changed within a context")
        for length, noise in itertools.product(domains[3], domains[4]):
            left, right = (unit[(voice, "actor", "actor_first", length, noise)] for voice in domains[0])
            check(left[3] == right[3] and left[1]["question"] == right[1]["question"] and
                  left[1]["choices"] == right[1]["choices"] and left[-1] == right[-1],
                  "voice edits alter out-of-event text or answer geometry")
    units = len(groups)
    check(units == EXPECTED_UNITS[phase] and len(reader) == 32 * units and set(unit_ordinals) == set(range(units)),
          "fixed source-unit and row counts are not met")
    expected_rota = {(v[0], frame[0]): roster["repetitions_per_verb_template"] for v in roster["verbs"] for frame in roster["templates"]}
    check(simple_counts == expected_rota and counters["slot-0"] == counters["slot-1"] == len(reader) // 2,
          "source family roster or supervised slot marginal changed")
    return {"units": units, "independently_parsed_rows": len(reader), "exact_role_disagreements": 0,
            "row_counts_by_gold_slot": {key: counters[key] for key in ("slot-0", "slot-1")},
            "mean_context_whitespace_words": {length: counters[f"context-{length}-whitespace-words"] / (len(reader) / 2) for length in fac["lengths"]},
            "number_of_role_conflict_rows": len(reader) // 2, "unique_entry_ids": len(entry_pool),
            "crossed_unit_tiles": units}, entry_pool


def generated_negative_controls(spec):
    from copy import deepcopy

    actor, other = "Brevon", "Caldin"
    event, filler1, filler2 = "E111111111111", "E222222222222", "E333333333333"
    context = (f"Entry {event} | At dawn, {actor} greeted {other} in the courtyard.\n"
               f"Entry {filler1} | At dawn, Darven greeted Elvora in the courtyard.\n"
               f"Entry {filler2} | At dawn, Elvora was greeted by Darven in the courtyard.")
    record = {"id": "a" * 64, "context": context, "question": f"Which person performed the action in entry {event}?", "choices": [actor, other]}
    label = {"id": "a" * 64, "split": "train", "ordinal": 0, "role": "actor", "event": event, "length": "short",
             "noise": "neutral_other_names", "template": "dawn-courtyard", "verb": "greet", "voice": "active",
             "layout": "actor_first", "correct_slot": 0}
    roster = spec["splits"]["train"]
    check_truth(record, label, "train", spec, roster)
    wrong_label = dict(label, correct_slot=1)
    edits = [
        (record, wrong_label),
        (dict(record, context=context.replace(f"{actor} greeted {other}", f"{other} greeted {actor}")), label),
        (dict(record, context=context.replace(filler1, event)), label),
        (dict(record, question=record["question"].replace(event, "E444444444444")), label),
    ]
    for example, changed in edits:
        try:
            check_truth(example, changed, "train", spec, roster)
        except ValueError:
            continue
        raise ArithmeticError("generated malformed label or event-key control passed")
    return len(edits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    ns = parser.parse_args()
    spec = read_protocol()
    vocab = disjoint_vocab(spec)
    rejected = generated_negative_controls(spec)
    if ns.self_test:
        print("Generated parser, namespace disjointness, incorrect labels and event-anchor controls passed")
        return
    if not (ns.input and ns.out):
        parser.error("expected exact generated reader archive and aggregate destination")
    manifest_bytes = (ns.input / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    check(manifest["protocol_sha256"] == LOCK, "generator does not match the fixed study protocol")
    inventory, global_entries = {}, set()
    for phase, roster in spec["splits"].items():
        reader, truth = (load_rows(ns.input, manifest, f"{phase}-{arm}.jsonl") for arm in ("reader", "truth"))
        aggregate, entries = certify_split(phase, spec, roster, reader, truth)
        check(global_entries.isdisjoint(entries), "event keys reused across isolated splits")
        global_entries.update(entries)
        inventory[phase] = aggregate
    output = {"protocol": spec["protocol"], "protocol_sha256": LOCK, "independent_verifier_sha256": sha(Path(__file__).read_bytes()),
              "split_geometry": inventory, "roster_disjoint_counts": vocab, "exact_generated_negative_controls_rejected": rejected,
              "data_manifest_sha256": sha(manifest_bytes), "total_generated_rows": sum(v["independently_parsed_rows"] for v in inventory.values()),
              "qualification_gate_passed": True, "model_fit_or_scoring_performed": False}
    with ns.out.open("x") as out:
        out.write(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
