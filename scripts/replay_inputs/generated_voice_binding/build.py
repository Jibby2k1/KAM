"""Render the pinned synthetic factorial with separate reader and truth files."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

LOCK = "5fab29e0f5efef7a800df3815acfc8de2a56a16809c83e854bed747d0f215922"


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def stamp(*parts):
    return hashlib.sha256(wire(parts)).hexdigest()


def load():
    raw = Path(__file__).with_name("protocol.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("fixed generator protocol changed")
    return json.loads(raw)


def render(voice, person1, person2, verb, frame, grammar):
    _, past, participle = verb
    _, prefix, suffix = frame
    fmt = grammar["active_frame" if voice == "active" else "by_passive_frame"]
    return fmt.format(prefix=prefix, suffix=suffix, actor=person1, other=person2, past=past, past_participle=participle)


def make_entries(voice, length, noise, actors, distractors, verb, template, event, filler, ordinal, spec):
    fac, grammar = spec["factorial"], spec["grammar"]
    count = fac["lengths"][length]
    filler_people = tuple(reversed(actors)) if noise == "same_names_reversed_roles" else distractors
    entries = []
    for i, code in enumerate(filler[:count]):
        filler_voice = fac["target_voices"][(i + ordinal) % 2]
        action = render(filler_voice, *filler_people, verb, template, grammar)
        entries.append(f"Entry {code} | {action}")
    sentence = render(voice, *actors, verb, template, grammar)
    offset = fac["target_insertion_from_unit_ordinal_mod_3"][length][ordinal % 3]
    entries.insert(offset, f"Entry {event} | {sentence}")
    return "\n".join(entries)


def construct(name, subset, spec):
    fac = spec["factorial"]
    rows, labels, used_entries = [], [], set()
    factors = itertools.product(fac["target_voices"], fac["roles"], fac["layouts"], fac["lengths"], fac["noise"])
    factors = list(factors)
    design = itertools.product(subset["verbs"], subset["templates"], range(subset["repetitions_per_verb_template"]))
    for ordinal, (verb, template, repeat) in enumerate(design):
        registry = subset["seed"], name, verb[0], template[0], repeat
        unit = stamp("unit", *registry)
        selected = sorted(subset["names"], key=lambda candidate: stamp("sample", *registry, candidate))[:4]
        main, other = tuple(selected[:2]), tuple(selected[2:])
        keys = ["E" + stamp("event", *registry, i)[:12].upper() for i in range(1 + max(fac["lengths"].values()))]
        if len(set(keys)) != len(keys) or used_entries & set(keys):
            raise ArithmeticError("fixed event identities collide")
        used_entries.update(keys)
        event, filler = keys[0], keys[1:]
        for voice, role, layout, length, noise in factors:
            choices = list(main if layout == "actor_first" else main[::-1])
            answer = main[0 if role == "actor" else 1]
            row_id = stamp("presentation", unit, voice, role, layout, length, noise)
            context = make_entries(voice, length, noise, main, other, verb, template, event, filler, ordinal, spec)
            question = spec["grammar"]["queries"][role].format(event=event)
            rows.append({"id": row_id, "context": context, "question": question, "choices": choices})
            labels.append({"id": row_id, "unit_id": unit, "event": event, "ordinal": ordinal, "split": name,
                           "voice": voice, "role": role, "layout": layout, "length": length, "noise": noise,
                           "verb": verb[0], "template": template[0], "correct_slot": choices.index(answer)})
    return rows, labels, used_entries


def write(path, rows):
    payload = b"".join(wire(row) + b"\n" for row in rows)
    with path.open("xb") as out:
        out.write(payload)
    return {"sha256": hashlib.sha256(payload).hexdigest(), "rows": len(rows), "bytes": len(payload)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    spec = load()
    args.destination.mkdir()
    receipts, prior = {}, set()
    for phase, roster in spec["splits"].items():
        readers, truth, entries = construct(phase, roster, spec)
        if prior & entries:
            raise ValueError("entry identifiers shared between publisher splits")
        prior.update(entries)
        for key, rows in (("reader", readers), ("truth", truth)):
            path = args.destination / f"{phase}-{key}.jsonl"
            receipts[path.name] = write(path, rows)
    manifest = {"protocol_sha256": LOCK, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "files": receipts}
    with (args.destination / "manifest.json").open("xb") as out:
        out.write(wire(manifest) + b"\n")


if __name__ == "__main__":
    main()
