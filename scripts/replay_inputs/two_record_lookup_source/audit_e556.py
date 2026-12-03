"""Independently recompile E556 from the registry and check exact outcome-free controls."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations, product
import json
from pathlib import Path
import re
from stat import S_IMODE


HERE = Path(__file__).resolve().parent
REGISTRY = "aeeddbcdefc240178d373973fdfa5e5d37f7af15b9323343fa29458108635979"
PILOT = "8b7730ec06019d26702712f039ff86a89ce5f33e7ffb2430a53014d6b525bbf3"
PANELS = ("factual", "wrong-drawer")
COORD = {"width": 58, "record_code_indices": [12, 22], "record_drawer_indices": [16, 26],
         "query_drawer_index": 39, "menu_code_indices": [45, 47], "readout_index": 57}
FIELD = re.compile(r"The keeper assigned code ([a-z]{5}) to drawer ([0-9]{3})\.")
QUESTION = re.compile(r"Question: Which code did the keeper assign to drawer ([0-9]{3})\?")
MENU = re.compile(r"Choose one code: ([a-z]{5}) or ([a-z]{5})\.")


def sha(data):
    return sha256(data).hexdigest()


def read(path, pin, cap, owner=False):
    assert path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= cap, "file-bounds"
    if owner:
        assert S_IMODE(path.stat().st_mode) == 0o600, "owner-file-mode"
    data = path.read_bytes()
    assert sha(data) == pin, "file-pin"
    return data


def wire_line(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            + "\n").encode("ascii")


def check_directory(path, exact):
    assert path.is_dir() and not path.is_symlink() and S_IMODE(path.stat().st_mode) == 0o700
    assert {p.name for p in path.iterdir()} == set(exact), "complete-owner-file-roster"


def setup(folder):
    lock = json.loads(read(HERE / "REGISTRATION_E556.json", REGISTRY, 8192))
    settings = lock["tokenizer"]
    assert version("tokenizers") == settings["tokenizers_version"]
    config = json.loads(read(folder / "tokenizer_config.json", settings["tokenizer_config.json"], 10_485_760))
    assert config["bos_token"] == "<|begin_of_text|>" and "trim" in config["chat_template"]
    tok_bytes = read(folder / "tokenizer.json", settings["tokenizer.json"], 10_485_760)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tok_bytes.decode("utf-8"))
    assert tok.get_vocab_size() == settings["vocab"] and tok.token_to_id(config["bos_token"]) == settings["bos"]
    assert lock["primary"]["families_at_least"] == 48 and lock["primary"]["exact_ties"] == "failure"
    return lock, tok


def assignment_roster():
    def address(domain, number):
        return sha(("kam-e556-%s-v1|%d" % (domain, number)).encode("ascii")), number
    locations = sorted(range(64), key=lambda i: address("cell", i))
    result = {}
    for order, triple in enumerate(product(range(2), repeat=3)):
        cell = locations[8 * order:8 * (order + 1)]
        by_sign = sorted(cell, key=lambda i: address("orient", i))
        for direction in range(2):
            group = by_sign[4 * direction:4 * (direction + 1)]
            cut = sorted(group, key=lambda i: address("shuffle", i))[:2]
            for slot in group:
                result[slot] = triple + (direction, int(slot in cut))
    return result


def slot_index(encoding, span, surface):
    start, end = span
    indices = {encoding.char_to_token(offset) for offset in range(start, end)}
    if len(indices) != 1 or None in indices:
        return None
    index = indices.pop()
    lo, hi = encoding.offsets[index]
    if hi != end or lo > start or surface[lo:hi].lstrip() != surface[start:end]:
        return None
    return index


def reconstruct(tmpl, drawers, candidate, plan):
    target, appear, menu_order, orientation, _ = plan
    choice = candidate[menu_order], candidate[menu_order ^ 1]
    order = appear, appear ^ 1
    rendered = []
    for secondary, panel in enumerate(PANELS):
        asked = target ^ secondary
        for world in (0, 1):
            by_drawer = [candidate[orientation ^ world], candidate[orientation ^ world ^ 1]]
            body = tmpl["lead"] + "".join(
                tmpl["record"].format(code=by_drawer[i], drawer=drawers[i]) for i in order)
            body += tmpl["question"].format(drawer=drawers[asked])
            body += tmpl["menu"].format(first=choice[0], second=choice[1])
            rendered.append((panel, world, tmpl["user_header"] + body + tmpl["assistant_prefill"]))
    return rendered


def read_shape(h, text):
    records = list(FIELD.finditer(text))
    query = QUESTION.search(text)
    menu = MENU.search(text)
    assert len(records) == 2 and query and menu
    record_code = [slot_index(h, q.span(1), text) for q in records]
    record_drawer = [slot_index(h, q.span(2), text) for q in records]
    query_index = slot_index(h, query.span(1), text)
    menu_code = [slot_index(h, menu.span(i), text) for i in (1, 2)]
    if None in [*record_code, *record_drawer, query_index, *menu_code]:
        return None
    tokens = h.ids
    if len(tokens) != 58 or tokens[0] != 128000 or tokens.count(128000) != 1:
        return None
    observed = {"width": len(tokens), "record_code_indices": record_code, "record_drawer_indices": record_drawer,
                "query_drawer_index": query_index, "menu_code_indices": menu_code, "readout_index": len(tokens) - 1}
    assert observed == COORD, "complete-frozen-site-geometry"
    return records, query, menu, observed


def eligible(tok, rows):
    out = []
    for panel, world, text in rows:
        head = tok.encode(text, add_special_tokens=False)
        data = read_shape(head, text)
        if data is None:
            return None
        records, question, menu, coordinates = data
        words = menu.groups()
        suffixes = tok.encode_batch([text + " " + word for word in words], add_special_tokens=False)
        ids = [encoded.ids[-1] for encoded in suffixes]
        if (not all(encoded.ids[:-1] == head.ids for encoded in suffixes) or len(set(ids)) != 2 or
                any(t >= 128000 for t in ids) or [head.ids[i] for i in coordinates["menu_code_indices"]] != ids or
                [tok.decode([t], skip_special_tokens=False) for t in ids] != [" " + word for word in words]):
            return None
        if set(head.ids[i] for i in coordinates["record_code_indices"]) != set(ids):
            return None
        if any(head.ids.count(t) != 2 for t in ids):
            return None
        readout = tok.decode(head.ids[-1:])
        assert readout == " is" and tok.decode(head.ids, skip_special_tokens=False) == text
        assert [encoded.ids + [tok.token_to_id("<|eot_id|>")] for encoded in suffixes] == [
            tok.encode(text + " " + word + "<|eot_id|>", add_special_tokens=False).ids for word in words]
        matching = [record.group(1) for record in records if record.group(2) == question.group(1)]
        assert len(matching) == 1 and matching[0] in words
        truth_id = ids[words.index(matching[0])]
        other_id = ids[1 - words.index(matching[0])]
        out.append((panel, world, text, tuple(head.ids), truth_id, other_id))
    return out


def checks_only(first, second, coords):
    assert len(first) == len(second)
    return {i for i, (a, b) in enumerate(zip(first, second)) if a != b} == set(coords)


def gate(margins):
    return all(margin > 0 for margin in margins)


def markers(rows, shuffle):
    factual, alternate = rows[:2], rows[2:]
    for left, right in (factual, alternate):
        assert checks_only(left[3], right[3], (12, 22)) and Counter(left[3]) == Counter(right[3])
        assert tuple(left[3][i] for i in (12, 22)) == tuple(right[3][i] for i in (22, 12))
        assert (left[4], left[5]) == (right[5], right[4])
    for factual_row, alternate_row in zip(factual, alternate):
        assert checks_only(factual_row[3], alternate_row[3], (39,))
        assert (factual_row[4], factual_row[5]) == (alternate_row[5], alternate_row[4])

    # A code-ID bag scorer selects the same candidate in both worlds.
    bag = gate([other - target for _, _, _, _, target, other in factual])
    last = gate([int(tokens[22] == target) - int(tokens[22] == other)
                 for _, _, _, tokens, target, other in factual])
    menu = gate([int(tokens[47] == target) - int(tokens[47] == other)
                 for _, _, _, tokens, target, other in factual])
    # Use the same query-blind prediction on matched requested/other drawer rows.
    blind = gate([int(tokens[22] == target) - int(tokens[22] == other)
                  for _, _, _, tokens, target, other in rows])
    oracle = gate([1, 1])
    shuffle_oracle = gate([-1, -1] if shuffle else [1, 1])
    assert not gate([0, 1]) and not gate([1, 0]) and not gate([0, 0])
    return dict(bag_both=bag, last_record_both=last, fixed_menu_both=menu,
                query_blind_all_four=blind, generated_oracle_both=oracle,
                oracle_under_owner_shuffle_both=shuffle_oracle)


def independent(tok, lock):
    panels = {pn: {"prompts.owner.jsonl": bytearray(), "keys.owner.jsonl": bytearray()} for pn in PANELS}
    roster = assignment_roster()
    checks, cells, shuffle_counts, cues = Counter(), Counter(), Counter(), set()
    rejected = 0
    for slot in range(64):
        family = sha(("kam-e556-family-v1|%d" % slot).encode("ascii"))
        plan = roster[slot]
        cell, orientation, flip = plan[:3], plan[-2], plan[-1]
        cells[cell, orientation] += 1
        shuffle_counts[cell, orientation] += flip
        words = sorted(lock["codes"], key=lambda code: (
            sha(("kam-e556-code-v1|%d|%s" % (slot, code)).encode("ascii")), code))
        drawers = [str(offset + slot) for offset in lock["drawers"]]
        accepted = None
        for candidate in combinations(words, 2):
            accepted = eligible(tok, reconstruct(lock["template"], drawers, candidate, plan))
            if accepted:
                break
            rejected += 1
        assert accepted is not None
        checks.update(markers(accepted, flip))
        for panel, world, text, tokens, target, other in accepted:
            stub = {"family": family, "panel": panel, "world": world}
            cue = tuple(sorted((target, other)))
            cues.update(cue)
            panels[panel]["prompts.owner.jsonl"] += wire_line(stub | {"text": text, "tokens": tokens} | COORD)
            panels[panel]["keys.owner.jsonl"] += wire_line(stub | {
                "candidate_ids_ascending": cue, "true_token_id": target, "other_token_id": other,
                "cell": cell, "shuffled_true_token_id": other if flip else target})
    assert set(cells.values()) == {4} and len(cells) == 16 and set(shuffle_counts.values()) == {2}
    assert len(shuffle_counts) == 16 and sum(shuffle_counts.values()) == 32
    assert checks == {"bag_both": 0, "last_record_both": 32, "fixed_menu_both": 0,
                      "query_blind_all_four": 0, "generated_oracle_both": 64,
                      "oracle_under_owner_shuffle_both": 32}
    return panels, {"families": 64, "families_per_orthogonal_cell": 8, "role_pairs_exact": 128,
                    "wrong_drawer_single_index_comparisons": 128, "rejected_code_trials": rejected,
                    "continuation_checks": 512, "selected_token_types": len(cues),
                    "synthetic_rule_both_world_successes": dict(sorted(checks.items()))}


def verify(pack, lock, expected, details):
    check_directory(pack, ("pilot.safe.json", *PANELS))
    seal = json.loads(read(pack / "pilot.safe.json", PILOT, 8192, owner=True))
    generators = HERE / "generate_e556.py"
    assert sha(generators.read_bytes()) == seal["producer_sha256"]
    assert seal["study"] == lock["study"] and seal["registration_sha256"] == REGISTRY
    assert seal["geometry"] == COORD and seal["tokenizer"] == lock["tokenizer"]
    assert seal["generated_only"] is True and not any(seal[field] for field in ("model_executed",
        "held_generated", "worker_key_staging_authorized", "factual_generation_authorized"))
    assert sum(seal["rejected_code_pair_trials_before_acceptance"].values()) == details["rejected_code_trials"]
    for panel, wanted in expected.items():
        check_directory(pack / panel, wanted)
        for filename, contents in wanted.items():
            pin = sha(contents)
            assert seal["panels"][panel][filename] == {"bytes": len(contents), "rows": 128, "sha256": pin}
            assert read(pack / panel / filename, pin, 125_000, owner=True) == contents
    return {"study": lock["study"], "pilot_sha256": PILOT, "streams_byte_exact": 4, "model_executed": False,
            "held_generated": False, "generated_only": True, **details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    args = p.parse_args()
    lock, tok = setup(args.tokenizer)
    records, summary = independent(tok, lock)
    print(wire_line(verify(args.pilot, lock, records, summary)).decode("ascii"), end="")


if __name__ == "__main__":
    main()
