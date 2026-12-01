"""Construct matched frozen-checkpoint record and key interventions."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

LOCK = "3d4379e11ee21c3d8e0b445fbaca6228bd5d4cb3ff36377577af627aca038a16"


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("fixed source SHA-256 changed")
    return raw


def spec():
    return json.loads(checked(Path(__file__).with_name("protocol.json"), LOCK))


def stamp(*parts):
    return sha(wire(parts))


def key(*parts):
    return "E" + stamp(*parts)[:12].upper()


def near(target, ordinal):
    i, offset = ordinal % 12 + 1, 1 + ordinal // 12
    return target[:i] + format((int(target[i], 16) + offset) % 16, "X") + target[i + 1:]


def roster():
    scenes = {}
    for position, nnear in itertools.product(("first", "middle", "last"), (0, 4, 8)):
        scenes[f"pos_{position}_near{nnear}"] = (8, position, nnear, "balanced", "reverse", "valid")
    for length, mix in itertools.product((16, 32), ("balanced", "all_active", "all_passive")):
        scenes[f"len{length}_{mix}"] = (length, "middle", 0, mix, "reverse", "valid")
    scenes["neutral"] = (8, "middle", 0, "balanced", "neutral", "valid")
    scenes["reference_swap"] = (8, "middle", 0, "balanced", "reverse", "reference_swap")
    for status in spec()["panel"]["invalid"]:
        scenes[status] = (8, "middle", 8 if status == "only_near" else 0, "balanced", "reverse", status)
    return scenes


def frame(voice, actors, verb, template, grammar):
    _, prefix, suffix = template
    _, past, participle = verb
    caption = grammar["active_frame" if voice == "active" else "by_passive_frame"]
    return caption.format(prefix=prefix, suffix=suffix, actor=actors[0], other=actors[1], past=past, past_participle=participle)


def build(src, output):
    config = spec()
    grammar = json.loads(checked(src / "protocol.json", config["original_lock"]["source_grammar_sha256"]))
    heldout = grammar["splits"]["transfer"]
    scenes = roster()
    data, key_file = [], []
    for verb, template, block in itertools.product(heldout["verbs"], heldout["templates"], range(2)):
        parts = (config["stress_source"]["seed"], verb[0], template[0], block)
        unit = stamp("stress-unit", *parts)
        names = sorted(heldout["names"], key=lambda name: stamp("stress-name", *parts, name))[:4]
        base, alternate = names[:2], names[2:]
        anchor = key("stress-target", *parts)
        far = [key("stress-filler", *parts, k) for k in range(33)]
        if len(set(far)) != len(far) or any(sum(a != b for a, b in zip(anchor, q, strict=True)) < 4 for q in far):
            raise ValueError("pinned far header does not match separation gate")
        for scene, (number, place, nnear, mix, noise, status) in scenes.items():
            for voice, role, layout in itertools.product(("active", "by_passive"), ("actor", "other"), ("actor_first", "other_first")):
                key_filler = [near(anchor, j) if j < nnear else far[j] for j in range(number)]
                if status in ("duplicate_two", "duplicate_three"):
                    key_filler[:(1 if status == "duplicate_two" else 2)] = [anchor] * (1 if status == "duplicate_two" else 2)
                text_filler = []
                for j, id_ in enumerate(key_filler):
                    filler_voice = ("active" if j % 2 == 0 else "by_passive") if mix == "balanced" else ("active" if mix == "all_active" else "by_passive")
                    filler_roles = alternate if noise == "neutral" else base[::-1]
                    text_filler.append(f"Entry {id_} | " + frame(filler_voice, filler_roles, verb, template, grammar["grammar"]))
                id_target = far[-1] if status == "missing_exact" else near(anchor, 32) if status == "only_near" else anchor
                actual_target_roles = alternate if status == "exact_wrong_names" else base
                position = {"first": 0, "middle": number // 2, "last": number}[place]
                text_filler.insert(position, f"Entry {id_target} | " + frame(voice, actual_target_roles, verb, template, grammar["grammar"]))
                reference = key_filler[0] if status == "reference_swap" else anchor
                question = grammar["grammar"]["queries"][role].format(event=reference)
                choices = base if layout == "actor_first" else base[::-1]
                if status in ("valid", "reference_swap"):
                    roles = base[::-1] if status == "reference_swap" else base
                    answer = choices.index(roles[0 if role == "actor" else 1])
                else:
                    answer = None
                row_id = stamp("stress-row", unit, scene, voice, role, layout)
                data.append({"id": row_id, "context": "\n".join(text_filler), "question": question, "choices": choices})
                key_file.append({"id": row_id, "unit": unit, "scene": scene, "voice_origin": voice, "role": role,
                                 "layout_origin": layout, "gold_slot": answer, "verb": verb[0]})
    output.mkdir(mode=0o700)
    receipt = {}
    for name, rows in (("readers.jsonl", data), ("truth.jsonl", key_file)):
        raw = b"".join(wire(row) + b"\n" for row in rows)
        target = output / name
        target.write_bytes(raw)
        target.chmod(0o600)
        receipt[name] = {"sha256": sha(raw), "rows": len(rows), "bytes": len(raw)}
    metadata = {"protocol_sha256": LOCK, "construct_sha256": sha(Path(__file__).read_bytes()), "files": receipt,
                "scenarios": sorted(scenes), "no_training": True}
    (output / "manifest.json").write_bytes(wire(metadata) + b"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grammar", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.grammar, args.output)
