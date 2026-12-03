"""Compile the frozen generated E556 pilot. All model and score paths are outside this program."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations, product
import json
import os
from pathlib import Path
from string import Formatter
import tempfile


ROOT = Path(__file__).resolve().parent
REGISTRATION = "aeeddbcdefc240178d373973fdfa5e5d37f7af15b9323343fa29458108635979"
PANELS = ("factual", "wrong-drawer")
FIELDS = ("record_codes", "record_drawers", "query_drawer", "menu")


class NotRepresentable(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise ValueError("e556-" + reason)


def digest(raw):
    return sha256(raw).hexdigest()


def lock():
    raw = (ROOT / "REGISTRATION_E556.json").read_bytes()
    require(digest(raw) == REGISTRATION, "pre-tokenizer-registration-pin")
    return json.loads(raw)


def get_tokenizer(folder, settings):
    require(version("tokenizers") == settings["tokenizers_version"], "tokenizer-library-version")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 10_485_760 and
                digest(path.read_bytes()) == settings[name], "tokenizer-file-pin")
    from tokenizers import Tokenizer
    engine = Tokenizer.from_file(str(folder / "tokenizer.json"))
    require(engine.get_vocab_size() == settings["vocab"] and
            engine.token_to_id("<|begin_of_text|>") == settings["bos"], "tokenizer-bos-vocabulary")
    return engine


def as_bytes(row):
    return json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii") + b"\n"


def ordered(slots, domain):
    return sorted(slots, key=lambda index: (digest(f"kam-e556-{domain}-v1|{index}".encode("ascii")), index))


def control_plan(n):
    controls = {}
    randomized = ordered(range(n), "cell")
    cells = list(product((0, 1), repeat=3))
    require(n == len(cells) * 8, "balanced-cell-cardinality")
    for cell, start in zip(cells, range(0, n, 8)):
        members = ordered(randomized[start:start + 8], "orient")
        for orientation, offset in ((0, 0), (1, 4)):
            subcell = ordered(members[offset:offset + 4], "shuffle")
            for i, slot in enumerate(subcell):
                controls[slot] = cell, orientation, i < 2
    return controls


def code_priority(slot, word):
    return digest(f"kam-e556-code-v1|{slot}|{word}".encode("ascii")), word


def render(template, drawers, assignments, order, request, menu):
    pieces = [template["user_header"], template["lead"]]
    spans = {field: [] for field in FIELDS}
    length = sum(map(len, pieces))

    def add(stencil, named):
        nonlocal length
        for head, field, _, _ in Formatter().parse(stencil):
            pieces.append(head)
            length += len(head)
            if field is None:
                continue
            value, target = named[field]
            spans[target].append((length, length + len(value)))
            pieces.append(value)
            length += len(value)

    for logical in (order, 1 - order):
        add(template["record"], {"code": (assignments[logical], "record_codes"),
                                 "drawer": (drawers[logical], "record_drawers")})
    add(template["question"], {"drawer": (drawers[request], "query_drawer")})
    add(template["menu"], {"first": (menu[0], "menu"), "second": (menu[1], "menu")})
    pieces.append(template["assistant_prefill"])
    text = "".join(pieces)
    require(text.isascii() and tuple(map(len, spans.values())) == (2, 2, 1, 2), "literal-renderer")
    return text, spans


def position(encoding, text, start, end):
    overlapping = [i for i, (lo, hi) in enumerate(encoding.offsets) if lo < end and start < hi]
    if len(overlapping) != 1:
        raise NotRepresentable("split-field")
    i = overlapping[0]
    lo, hi = encoding.offsets[i]
    if not (lo <= start and hi == end and text[lo:hi].lstrip() == text[start:end]):
        raise NotRepresentable("field-boundary")
    return i


def compile_text(tok, template, token_settings, drawers, assignments, order, request, menu):
    text, spans = render(template, drawers, assignments, order, request, menu)
    base = tok.encode(text, add_special_tokens=False)
    coords = {key: [position(base, text, *entry) for entry in spans[key]] for key in spans}
    candidates = []
    for code, i in zip(menu, coords["menu"]):
        joined = tok.encode(text + template["continuation"] + code, add_special_tokens=False)
        if (len(joined.ids) != len(base.ids) + 1 or joined.ids[:-1] != base.ids or base.ids[i] != joined.ids[-1]
                or not 0 <= joined.ids[-1] < token_settings["bos"]
                or tok.decode([joined.ids[-1]]) != template["continuation"] + code):
            raise NotRepresentable("continuation-token")
        candidates.append(joined.ids[-1])
    if (len(set(candidates)) != 2 or set(base.ids[i] for i in coords["record_codes"]) != set(candidates)
            or any(base.ids.count(token) != 2 for token in candidates)):
        raise NotRepresentable("candidate-token-identity")
    if base.ids[0] != token_settings["bos"] or base.ids.count(token_settings["bos"]) != 1:
        raise NotRepresentable("exact-bos")
    return text, base.ids, coords, dict(zip(menu, candidates)), spans


def changed(a, b):
    require(len(a) == len(b), "equal-width")
    return {i for i, (x, y) in enumerate(zip(a, b)) if x != y}


def test_roles(bundle):
    data = [row for panel in PANELS for row in bundle[panel]]
    _, tokens, shape, mapping, char = data[0]
    if any(row[2:] != (shape, mapping, char) or len(row[1]) != len(tokens) for row in data):
        raise NotRepresentable("matched-placement")
    source_sites = set(shape["record_codes"])
    drawer_site = set(shape["query_drawer"])
    source_chars = {i for a, b in char["record_codes"] for i in range(a, b)}
    drawer_chars = {i for a, b in char["query_drawer"] for i in range(a, b)}

    for first, second in bundle.values():
        a, b = first[1], second[1]
        require(changed(a, b) == source_sites and Counter(a) == Counter(b), "swap-only-multiset")
        lo, hi = shape["record_codes"]
        require(a[lo] == b[hi] and a[hi] == b[lo] and
                changed(first[0], second[0]) <= source_chars, "exact-oriented-code-transposition")
    for same, opposite in zip(bundle[PANELS[0]], bundle[PANELS[1]]):
        a, b = same[1], opposite[1]
        require(changed(a, b) == drawer_site and changed(same[0], opposite[0]) <= drawer_chars,
                "wrong-drawer-single-query-coordinate")
    return {"width": len(tokens), "record_code_indices": shape["record_codes"],
            "record_drawer_indices": shape["record_drawers"], "query_drawer_index": shape["query_drawer"][0],
            "menu_code_indices": shape["menu"], "readout_index": len(tokens) - 1}


def compile_family(tok, settings, slot, control, rejections):
    (request, presentation, choice_order), orientation, shuffle = control
    template = settings["template"]
    drawers = [str(base + slot) for base in settings["drawers"]]
    ranked_codes = sorted(settings["codes"], key=lambda word: code_priority(slot, word))
    for pair in combinations(ranked_codes, 2):
        menu = pair if choice_order == 0 else pair[::-1]
        records = {panel: [] for panel in PANELS}
        labels = {panel: [] for panel in PANELS}
        try:
            for panel_no, panel in enumerate(PANELS):
                query = request ^ panel_no
                for world in settings["worlds"]:
                    flip = orientation ^ world
                    assignments = (pair[flip], pair[flip ^ 1])
                    records[panel].append(
                        compile_text(tok, template, settings["tokenizer"], drawers, assignments,
                                     presentation, query, menu))
                    labels[panel].append(assignments[query])
            uniform = test_roles(records)
        except NotRepresentable as problem:
            rejections[str(problem)] += 1
            continue

        family = digest(f"kam-e556-family-v1|{slot}".encode("ascii"))
        prompts, targets = {}, {}
        for panel in PANELS:
            prompts[panel], targets[panel] = [], []
            for world, (row, true) in enumerate(zip(records[panel], labels[panel])):
                text, tokens, _, candidate_ids, _ = row
                base = dict(family=family, panel=panel, world=world)
                prompts[panel].append(base | dict(text=text, tokens=tokens, **uniform))
                true_id = candidate_ids[true]
                other_id = next(tid for tid in candidate_ids.values() if tid != true_id)
                targets[panel].append(base | {
                    "candidate_ids_ascending": sorted(candidate_ids.values()),
                    "true_token_id": true_id, "other_token_id": other_id,
                    "cell": list(control[0]),
                    "shuffled_true_token_id": other_id if shuffle else true_id})
        return prompts, targets, uniform
    raise ValueError("e556-insufficient-exact-two-code-families")


def dataset(tok, settings):
    n = settings["family_count"]
    controls = control_plan(n)
    rejections = Counter()
    prompts, targets = ({panel: [] for panel in PANELS} for _ in range(2))
    shape = None
    for slot in range(n):
        p, k, shape_here = compile_family(tok, settings, slot, controls[slot], rejections)
        if shape is None:
            shape = shape_here
        require(shape_here == shape, "common-cohort-shape")
        for panel in PANELS:
            prompts[panel].extend(p[panel])
            targets[panel].extend(k[panel])
    return {panel: {"prompts.owner.jsonl": b"".join(map(as_bytes, prompts[panel])),
                    "keys.owner.jsonl": b"".join(map(as_bytes, targets[panel]))} for panel in PANELS}, shape, rejections


def write_owner(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(raw)
    return {"sha256": digest(raw), "bytes": len(raw), "rows": raw.count(b"\n")}


def seal(dest, settings, wires, shape, rejections):
    require(dest.is_absolute() and dest.parent.resolve(strict=True) == dest.parent and
            not dest.exists() and not dest.is_symlink(), "new-canonical-owner-destination")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".e556-compile-") as temporary:
        work = Path(temporary) / "pilot"
        work.mkdir(mode=0o700)
        files = {}
        for panel, content in wires.items():
            directory = work / panel
            directory.mkdir(mode=0o700)
            files[panel] = {name: write_owner(directory / name, raw) for name, raw in content.items()}
        summary = {"study": settings["study"], "registration_sha256": REGISTRATION,
                   "producer_sha256": digest(Path(__file__).read_bytes()), "tokenizer": settings["tokenizer"],
                   "geometry": shape, "panels": files, "synthetic_families": 64,
                   "families_per_balance_cell": 8, "label_shuffle_families_reoriented": 32,
                   "rejected_code_pair_trials_before_acceptance": dict(sorted(rejections.items())),
                   "model_executed": False, "held_generated": False, "worker_key_staging_authorized": False,
                   "factual_generation_authorized": False, "generated_only": True}
        pin = write_owner(work / "pilot.safe.json", as_bytes(summary))["sha256"]
        require(not dest.exists() and not dest.is_symlink(), "owner-destination-free")
        work.rename(dest)
    return pin


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    settings = lock()
    tok = get_tokenizer(args.tokenizer, settings["tokenizer"])
    wires, shape, rejections = dataset(tok, settings)
    print(seal(args.output, settings, wires, shape, rejections))


if __name__ == "__main__":
    main()
