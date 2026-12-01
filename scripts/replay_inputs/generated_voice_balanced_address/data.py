"""Fixed generated matched address supervision and independent source geometry check."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

LOCK = "33dcb0b52a8d427531c2c092fd36b5a721b3aeb793c722e9f1f242fd133c1627"
VOICES, ROLES, LAYOUTS = ("active", "by_passive"), ("actor", "other"), (0, 1)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def key(*parts):
    return "E" + sha(wire(parts))[:12].upper()


def read(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError("sealed artifact SHA-256 changed")
    return raw


def spec():
    return json.loads(read(Path(__file__).with_name("protocol.json"), LOCK))


def load_module(path, expected, name):
    read(path, expected)
    module_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def panels(phase):
    result = {f"{token}_{noise}": (n, noise, "balanced", "middle", "valid")
              for token, n in (("short", 4), ("long", 8)) for noise in ("neutral", "reverse")}
    if phase == "transfer":
        result.update({f"n{n}_{voice}": (n, "reverse", voice, "middle", "valid")
                       for n in (16, 32) for voice in ("balanced", "all_active", "all_passive")})
        result.update({f"position_{place}": (8, "reverse", "balanced", place, "valid") for place in ("first", "last")})
        result.update({name: (8, "reverse", "balanced", "middle", name) for name in spec()["transfer_panel"]["invalid"]})
    return result


def printed(voice, roles, verb, frame, grammar):
    code = "active_frame" if voice == "active" else "by_passive_frame"
    return grammar[code].format(prefix=frame[1], suffix=frame[2], actor=roles[0], other=roles[1], past=verb[1], past_participle=verb[2])


def near(identifier):
    return identifier[:-1] + format((int(identifier[-1], 16) + 1) % 16, "X")


def source_context(identity, voice, operation, names, verb, frame, grammar):
    num, noise, mix, pos, status = operation
    actor, other, da, db = names
    c0, c1, reverse = [key(identity, "special", i) for i in range(3)]
    shapes = [(c0, (actor, other), voice), (c1, (actor, other), voice), (reverse, (other, actor), voice)]
    filler = []
    for i in range(num - 2):
        role = (da, db) if noise == "neutral" else (other, actor)
        gramm = VOICES[i % 2] if mix == "balanced" else "active" if mix == "all_active" else "by_passive"
        filler.append((key(identity, "ordinary", i), role, gramm))
    special = [0, 1, 2]
    rotation = int(identity[-1], 16) % 3
    if status in ("missing_exact", "only_near", "wrong_names"):
        for index, original in ((0, c0), (2, reverse)):
            alternate = key(identity, "displaced", index) if status == "missing_exact" else near(original) if status == "only_near" else original
            shapes[index] = (alternate, (da, db) if status == "wrong_names" else shapes[index][1], voice)
    if status in ("duplicate_exact_two", "duplicate_exact_three"):
        copies = 1 if status == "duplicate_exact_two" else 2
        genuine = [(c0, (other, actor), voice)] * copies + [(reverse, (actor, other), voice)] * copies
        filler[:len(genuine)] = genuine
    selected = [shapes[j] for j in special[rotation:] + special[:rotation]]
    insertion = {"first": 0, "middle": len(filler) // 2, "last": len(filler)}[pos]
    entries = filler[:insertion] + selected + filler[insertion:]
    return "\n".join(f"Entry {k} | {printed(v, role, verb, frame, grammar)}" for k, role, v in entries), (c0, c1, reverse)


def build(old_dir, out):
    cfg = spec()
    upstream = json.loads(read(old_dir / "protocol.json", cfg["upstream_pins"]["original_grammar_sha256"]))
    grammar = upstream["grammar"]
    files = defaultdict(list)
    for phase, pool in cfg["splits"].items():
        options = panels(phase)
        for verb, frame, copy in itertools.product(pool["verbs"], pool["templates"], range(pool["repeats"])):
            latent = sha(wire((phase, pool["seed"], verb[0], frame[0], copy)))
            names = sorted(pool["names"], key=lambda name: sha(wire((latent, "person", name))))[:4]
            for panel, operation in options.items():
                for voice in VOICES:
                    body, addresses = source_context(latent, voice, operation, names, verb, frame, grammar)
                    for address, role, layout in itertools.product((0, 1), ROLES, LAYOUTS):
                        row_id = sha(wire((latent, panel, voice, address, role, layout)))
                        choices = names[:2] if layout == 0 else names[:2][::-1]
                        for arm in ("canonical", "balanced") if phase == "train" else ("balanced",):
                            route = addresses[0 if address == 0 else 1 if arm == "canonical" else 2]
                            query = grammar["queries"][role].format(event=route)
                            logical_idx = (1 if role == "other" else 0) ^ int(address == 1 and arm == "balanced")
                            answer = logical_idx ^ layout if operation[-1] == "valid" else None
                            files[(phase, arm, "reader")].append({"id": row_id, "context": body, "question": query, "choices": choices})
                            files[(phase, arm, "truth")].append({"id": row_id, "unit": latent, "panel": panel, "voice": voice,
                                "reference": address, "role": role, "layout": layout, "gold": answer, "verb": verb[0], "template": frame[0]})
    out.mkdir(mode=0o700)
    ledger = {}
    for (phase, arm, kind), rows in files.items():
        file = f"{phase}-{arm}-{kind}.jsonl"
        content = b"".join(wire(row) + b"\n" for row in rows)
        (out / file).write_bytes(content)
        ledger[file] = {"sha256": sha(content), "rows": len(rows), "bytes": len(content)}
    (out / "manifest.json").write_bytes(wire({"protocol_sha256": LOCK, "files": ledger, "data_code_sha256": sha(Path(__file__).read_bytes())}) + b"\n")


def rows(folder, ledger, phase, arm, kind):
    name = f"{phase}-{arm}-{kind}.jsonl"
    meta = ledger["files"][name]
    raw = read(folder / name, meta["sha256"])
    decoded = [json.loads(line) for line in raw.splitlines()]
    if len(decoded) != meta["rows"] or len(raw) != meta["bytes"] or len({row["id"] for row in decoded}) != len(decoded):
        raise ValueError("non-bijective generated source rows")
    return decoded


def validate_vocab(old, new):
    def inventories(s):
        return [set(s["names"]), {x for v in s["verbs"] for x in v}, {x for a in s["templates"] for x in a}]
    pooled = [set.union(*(p[i] for p in map(inventories, old.values()))) for i in range(3)]
    for roster in new.values():
        inventory = inventories(roster)
        if any(a & b for a, b in zip(inventory, pooled, strict=True)):
            raise ValueError("new transfer vocabulary intersects an earlier corpus or fit phase")
        pooled = [a | b for a, b in zip(inventory, pooled, strict=True)]


def inspect_row(oracle, row, label, pool, grammar, operation):
    if (set(row) != {"id", "context", "question", "choices"} or row["id"] != label["id"]
            or len(row["choices"]) != 2 or row["choices"][0] == row["choices"][1]):
        raise ValueError("reader metadata or choice schema changed")
    addr = oracle.KEY.findall(row["question"])
    if len(addr) != 1 or row["question"] != grammar["queries"][label["role"]].format(event=addr[0]):
        raise ValueError("ambiguous role/reference grammar")
    records = [oracle.parse_entry(line, pool) for line in row["context"].splitlines()]
    n, noise, mix, position, status = operation
    if len(records) != n + 1 or any(e.verb != label["verb"] or e.template != label["template"] for e in records):
        raise ValueError("fixed stress context length/lexical family changed")
    matches = [e for e in records if e.key == addr[0]]
    needed = {"missing_exact": 0, "only_near": 0, "duplicate_exact_two": 2, "duplicate_exact_three": 3}.get(status, 1)
    if len(matches) != needed:
        raise ValueError("unexpected exact key collision count")
    active_names = set(row["choices"])
    candidate = matches[0] if len(matches) == 1 else None
    expected = None
    if candidate is not None and {candidate.actor, candidate.other} == active_names:
        expected = row["choices"].index(candidate.actor if label["role"] == "actor" else candidate.other)
        if candidate.voice != label["voice"]:
            raise ValueError("the two addressed record voices do not match")
    if expected != label["gold"] or (expected is not None) != (status == "valid"):
        raise ValueError("independent parse failed gold slot or validity")
    if status == "only_near" and not any(sum(a != b for a, b in zip(e.key, addr[0], strict=True)) == 1 for e in records):
        raise ValueError("missing near key under intended distractor")
    # Special records share their target voice, and the ordinary filler sequence supplies the registered mixture.
    if status == "valid":
        insert = {"first": 0, "middle": (n - 2) // 2, "last": n - 2}[position]
        special, ordinary = records[insert:insert + 3], records[:insert] + records[insert + 3:]
        if candidate not in special or len({(e.actor, e.other) for e in special}) != 2 or sum(e.actor == special[0].actor for e in special) not in (1, 2):
            raise ValueError("special records no longer form a two-canonical/one-reversed context")
        if any(e.voice != label["voice"] for e in special):
            raise ValueError("special records differ in voice")
        expected_mix = [VOICES[i % 2] if mix == "balanced" else "active" if mix == "all_active" else "by_passive" for i in range(n - 2)]
        if [e.voice for e in ordinary] != expected_mix:
            raise ValueError("ordinary filler mixture changed")
        native_roles = Counter((e.actor, e.other) for e in special)
        reversed_roles = next(role for role, n_role in native_roles.items() if n_role == 1)
        if noise == "reverse":
            if any((e.actor, e.other) != reversed_roles for e in ordinary):
                raise ValueError("ordinary reversed filler has the wrong two ordered roles")
        elif any(set((e.actor, e.other)) & active_names for e in ordinary):
            raise ValueError("neutral filler unexpectedly mentions a candidate")
    return addr[0], expected


def qualify(old_dir, source):
    cfg = spec()
    old = json.loads(read(old_dir / "protocol.json", cfg["upstream_pins"]["original_grammar_sha256"]))
    validate_vocab(old["splits"], cfg["splits"])
    oracle = load_module(old_dir / "verify.py", cfg["upstream_pins"]["source_parser_sha256"], "sealed_voice_grammar_oracle")
    raw_manifest = (source / "manifest.json").read_bytes()
    ledger = json.loads(raw_manifest)
    if ledger["protocol_sha256"] != LOCK:
        raise ValueError("source manifest protocol drift")
    counts, panels_by_phase = {}, {}
    for phase, pool in cfg["splits"].items():
        panel = panels(phase)
        table = {}
        for arm in ("canonical", "balanced") if phase == "train" else ("balanced",):
            rec, gold = [rows(source, ledger, phase, arm, kind) for kind in ("reader", "truth")]
            checks = {}
            grouped = defaultdict(dict)
            for r, t in zip(rec, gold, strict=True):
                addr, prediction = inspect_row(oracle, r, t, pool, old["grammar"], panel[t["panel"]])
                key = (t["unit"], t["panel"], t["voice"], t["role"], t["layout"])
                grouped[key][t["reference"]] = (r, addr, prediction)
                checks[r["id"]] = (r, t, addr, prediction)
            if len(checks) != len(panel) * pool["units"] * 16:
                raise ValueError("source slate count mismatch")
            if {len(choices) for choices in grouped.values()} != {2}:
                raise ValueError("one source role/layout tile is missing an address")
            if phase == "transfer":
                anchored = {(t["unit"], t["voice"], t["role"], t["layout"], t["reference"]): r
                            for r,t in zip(rec,gold,strict=True) if t["panel"] == "long_reverse"}
                for r,t in zip(rec,gold,strict=True):
                    if t["panel"].startswith("position_"):
                        origin = anchored[(t["unit"], t["voice"], t["role"], t["layout"], t["reference"])]
                        if (r["choices"], r["question"], sorted(r["context"].splitlines())) != (origin["choices"], origin["question"], sorted(origin["context"].splitlines())):
                            raise ValueError("special-record placement changed source lexical text or query")
            pair_count = 0
            for slot_pair in grouped.values():
                first, second = slot_pair[0], slot_pair[1]
                if first[0]["context"] != second[0]["context"] or first[0]["choices"] != second[0]["choices"] or first[1] == second[1]:
                    raise ValueError("the pair varies more than the valid address")
                if (first[2] is None) != (second[2] is None):
                    raise ValueError("one key in a scope-invalid pair is answerable")
                if first[2] is not None:
                    if first[2] ^ second[2] != int(arm == "balanced"):
                        raise ValueError("query-target counterbalancing failed")
                    pair_count += 1
            labels = Counter(r["gold"] for r in gold)
            if labels[0] != labels[1]:
                raise ValueError("gold slot imbalance")
            data_ = {"rows": len(rec), "distinct_contexts": len({r["context"] for r in rec}),
                     "unique_context_question_choices": len({(r["context"], r["question"], tuple(r["choices"])) for r in rec}),
                     "valid_matched_key_pairs": pair_count, "invalid_rows": labels[None]}
            if data_["unique_context_question_choices"] != len(rec) or data_["distinct_contexts"] != pool["units"] * len(panel) * 2:
                raise ValueError("matched distinct queries or context count failed")
            counts[f"{phase}_{arm}"] = data_
            table[arm] = checks
        if phase == "train":
            a, b = table["canonical"], table["balanced"]
            if list(a) != list(b):
                raise ValueError("source row exposure schedule not exactly paired")
            for row_id, (r, label, key, y) in a.items():
                s, tgt, route, yy = b[row_id]
                if (r["context"], r["choices"]) != (s["context"], s["choices"]) or label["reference"] != tgt["reference"]:
                    raise ValueError("matched training arms differ beyond the declared key/answer treatment")
                reference = label["reference"]
                if int(key != route) != reference or (y ^ yy) != reference:
                    raise ValueError("treatment does not balance key and gold reversals exactly")
        panels_by_phase[phase] = list(panel)
    return {"protocol_sha256": LOCK, "data_manifest_sha256": sha(raw_manifest), "no_model_scores_in_qualification": True,
            "all_matched_source_checks_passed": True, "source_counts": counts, "panels_by_phase": panels_by_phase}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("build", "qualify"))
    p.add_argument("--grammar", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.phase == "build":
        build(a.grammar, a.source)
    else:
        with a.out.open("x") as stream:
            stream.write(json.dumps(qualify(a.grammar, a.source), sort_keys=True, indent=2) + "\n")
