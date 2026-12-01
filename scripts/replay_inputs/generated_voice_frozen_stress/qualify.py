"""Check stress intervention geometry independently of generator labels and checkpoints."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import itertools
import json
from pathlib import Path
import sys

from build_stress import LOCK, checked, roster, sha, spec


def check(value, message):
    if not value:
        raise ValueError(message)


def indexed(folder, manifest, name):
    item = manifest["files"][name]
    raw = checked(folder / name, item["sha256"])
    out = {obj["id"]: obj for obj in map(json.loads, raw.splitlines())}
    check(len(raw) == item["bytes"] and len(out) == item["rows"] == 4224, "dataset count or address changed")
    return out


def independent_parser(dir_, pins):
    path = dir_ / "verify.py"
    checked(path, pins["source_geometry_verifier_sha256"])
    module_spec = importlib.util.spec_from_file_location("original_voice_text_oracle", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


def decode(parser, row, grammar, pool):
    check(set(row) == {"id", "context", "question", "choices"}, "label or generation field in reader")
    reference = parser.KEY.findall(row["question"])
    check(len(reference) == 1, "question event address not readable")
    target, = reference
    roles = [role for role, fmt in grammar["queries"].items() if row["question"] == fmt.format(event=target)]
    check(len(roles) == 1, "question role could not be independently derived")
    role, = roles
    entries = [parser.parse_entry(line, pool) for line in row["context"].splitlines()]
    addressed = [e for e in entries if e.key == target]
    if len(addressed) == 1 and {addressed[0].actor, addressed[0].other} == set(row["choices"]):
        selected = addressed[0]
        answer = row["choices"].index(selected.actor if role == "actor" else selected.other)
    else:
        answer = None
    return role, target, entries, answer


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def run(grammar_dir, folder):
    settings = spec()
    pins = settings["original_lock"]
    cfg = json.loads(checked(grammar_dir / "protocol.json", pins["source_grammar_sha256"]))
    parser = independent_parser(grammar_dir, pins)
    grammar, heldout = cfg["grammar"], cfg["splits"]["transfer"]
    blob = (folder / "manifest.json").read_bytes()
    manifest = json.loads(blob)
    check(manifest["protocol_sha256"] == LOCK and manifest["scenarios"] == sorted(roster()), "stress source protocol drift")
    readers = indexed(folder, manifest, "readers.jsonl")
    truth = indexed(folder, manifest, "truth.jsonl")
    check(readers.keys() == truth.keys(), "unmatched reader and qualification rows")
    groups = defaultdict(dict)
    for id_, row in readers.items():
        label = truth[id_]
        role, key, records, answer = decode(parser, row, grammar, heldout)
        check(role == label["role"] and answer == label["gold_slot"], "independent roles or abstention truth disagree")
        cell = tuple(label[k] for k in ("scene", "voice_origin", "role", "layout_origin"))
        check(cell not in groups[label["unit"]], "duplicate stress cell")
        groups[label["unit"]][cell] = (row, key, records, answer, label)
    positions = {"first": lambda _: 0, "middle": lambda size: size // 2, "last": lambda size: size}
    scenes = roster()
    expected = set(itertools.product(scenes, ("active", "by_passive"), ("actor", "other"), ("actor_first", "other_first")))
    null = Counter()
    all_targets = set()
    for group in groups.values():
        check(set(group) == expected, "stress source unit is not a full crossed panel")
        target_set = {value[1] for cell, value in group.items() if cell[0] == "pos_middle_near0"}
        check(len(target_set) == 1 and all_targets.isdisjoint(target_set), "base unit reference reuse")
        all_targets.update(target_set)
        for cell, observed in group.items():
            name, voice, role, layout = cell
            row, key, entries, answer, label = observed
            base = group[("pos_middle_near0", voice, role, layout)]
            base_role = base[2][4]
            n, at, close, mix, noise, status = scenes[name]
            pos = positions[at](n)
            check(len(entries) == n + 1 and all(entry.verb == base_role.verb and entry.template == base_role.template for entry in entries),
                  "wrong lexical identity or stress length")
            check(entries[pos].voice == voice and row["choices"] == base[0]["choices"], "target grammatical voice or static candidate layout drift")
            check((entries[pos].actor, entries[pos].other) == (base_role.actor, base_role.other) or status == "exact_wrong_names", "target semantics changed outside the designed mismatch")
            labels = [e.key for e in entries]
            exact = labels.count(key)
            expected_count = {"missing_exact": 0, "only_near": 0, "duplicate_two": 2, "duplicate_three": 3}.get(status, 1)
            check(exact == expected_count, "printed key equality geometry changed")
            if status not in {"duplicate_two", "duplicate_three"}:
                check(len(set(labels)) == len(labels), "unexpected off-target name collision")
            distractors = entries[:pos] + entries[pos + 1:]
            for index, filler in enumerate(distractors):
                expected_voice = ("active" if index % 2 == 0 else "by_passive") if mix == "balanced" else ("active" if mix == "all_active" else "by_passive")
                check(filler.voice == expected_voice, "adversarial/neutral voice balance mismatch")
                placement = (filler.actor, filler.other)
                acceptable = placement == (base_role.other, base_role.actor) if noise == "reverse" else set(placement).isdisjoint(base[0]["choices"])
                check(acceptable, "incorrect neutral/reversed filler role assignment")
            if status not in {"reference_swap", "duplicate_two", "duplicate_three"}:
                sep = [hamming(entry.key, key) for entry in distractors]
                check(sep.count(1) == close and all(x == 1 or x >= 4 for x in sep), "wrong near/far key distance")
            if status == "reference_swap":
                check(row["context"] == base[0]["context"] and row["question"] != base[0]["question"] and answer == 1 - base[3],
                      "reference swap must change just the requested exact entry and answer")
            elif status == "valid":
                check(answer == base[3] and key == base[1] and labels[pos] == key, "ordinary stress changed addressed truth")
            else:
                null[name] += 1
                check(answer is None, "invalid stress case should abstain")
            if name.startswith("pos_"):
                texts = [r.split(" | ", 1)[1] for r in row["context"].splitlines()]
                original = [r.split(" | ", 1)[1] for r in base[0]["context"].splitlines()]
                check(texts[pos] == original[4] and texts[:pos] + texts[pos + 1:] == original[:4] + original[5:],
                      "position/key-factor operation altered lexical content")
    check(len(all_targets) == len(groups) == 24 and set(null.values()) == {192} and len(null) == 5,
          "source unit or abstention panel count mismatch")
    return {"protocol_sha256": LOCK, "data_manifest_sha256": sha(blob), "total_rows": len(readers), "distinct_base_units": len(groups),
            "fixed_scenarios": len(roster()), "invalid_rows_by_scenario": dict(null), "independent_text_and_key_validation_passed": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("grammar", "source", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x") as out:
        out.write(json.dumps(run(a.grammar, a.source), sort_keys=True, indent=2) + "\n")
