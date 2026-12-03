"""Generated-only tokenizer and factorial canary for the pinned E631 design."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from string import Formatter

HERE = Path(__file__).resolve().parent
REGISTRATION_SHA = "119559671fbdc27e49ee80a7136a7814ad82efe902cef1de2b3c247aa72d26ee"


def sha(raw):
    return sha256(raw).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError("e631-" + reason)


def read_pin(path, hex_digest, max_bytes):
    require(path.is_file() and not path.is_symlink()
            and 0 < path.stat().st_size <= max_bytes, "bounded-public-source")
    raw = path.read_bytes()
    require(sha(raw) == hex_digest, "exact-source-fingerprint")
    return raw


def source_inventory(config, root, safe_grade):
    registered = [json.loads(read_pin(root / name, stamp, 65_536))
                  for name, stamp in config["ancestor_static_method_sha256"].items()
                  if name.endswith(".json")]
    by_file = {name.rpartition("/")[2]: value for name, value in zip(
        (n for n in config["ancestor_static_method_sha256"] if n.endswith(".json")), registered)}
    for name, stamp in config["ancestor_static_method_sha256"].items():
        if name.endswith(".sha256"):
            read_pin(root / name, stamp, 65_536)
    grade = json.loads(read_pin(safe_grade, config["e623_safe_assessment_sha256"], 262_144))
    require(grade["role"] == "assessment" and grade["families"] == 128
            and grade["technical_pass"] is True and grade["decision"]["stock_pass"] is True
            and grade["decision"]["whole_postquery_gate_by_mask"]["no-cut"] is True
            and grade["decision"]["localized_six_row_bands"] == ["B"]
            and grade["keys_stayed_local"] is True and grade["row_scores_or_targets_emitted"] is False,
            "scoped-positive-e623-safe-grade")
    old556 = by_file["REGISTRATION_E556.json"]
    old562 = by_file["REGISTRATION_E562.json"]["future_source_not_generated"]
    old587 = by_file["SOURCE_LOCK_E587.json"]
    old600 = by_file["REGISTRATION_E600.json"]
    old619 = by_file["REGISTRATION_E619.json"]
    aliases = {base + j for base in old556["drawers"] for j in range(old556["family_count"])}
    aliases.update(base + j for base in old587["assessment_drawer_bases"]
                   for j in range(old587["families_assessment"]))
    words = set(old556["codes"] + old562["fresh_generic_code_roster"] + old587["assessment_code_roster"])
    words.update(by_file["REGISTRATION_E532.json"]["code_words"])
    words.update(by_file["E541_TEMPLATE_LOCK.json"]["candidate_code_words"])
    for role in config["roles"]:
        aliases.update(base + j for base in old562[role]["drawer_bases"]
                       for j in range(old562[role]["families"]))
        low, high = old600["role_source"][role]["drawer_atoms_inclusive"]
        aliases.update(range(low, high + 1))
        words.update(old600["role_source"][role]["words"])
        low, high = old619["source_roles"][role]["alias_inclusive"]
        aliases.update(range(low, high + 1))
        words.update(old619["source_roles"][role]["codes"])
    require(config["tokenizer"] == old619["tokenizer"] == old556["tokenizer"], "same-tokenizer-source")
    return aliases, words


def tokenizer(config, folder):
    token_cfg = config["tokenizer"]
    require(version("tokenizers") == token_cfg["tokenizers_version"], "tokenizers-version")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        read_pin(folder / name, token_cfg[name], 10_485_760)
    from tokenizers import Tokenizer
    engine = Tokenizer.from_file(str(folder / "tokenizer.json"))
    require(engine.get_vocab_size() == token_cfg["vocab"]
            and engine.token_to_id("<|begin_of_text|>") == token_cfg["bos"], "vocabulary-bos")
    return engine


def changed(first, second):
    require(len(first) == len(second), "equal-token-width")
    return {i for i, (a, b) in enumerate(zip(first, second)) if a != b}


def render(template, aliases, code_words, record_order, requested, orientation, mirror, layout):
    parts = [template["header"], template["lead"]]
    positions = {"record_codes": [], "record_drawers": [], "query_drawer": [], "menu_codes": []}
    cursor = sum(map(len, parts))

    def append(fragment):
        nonlocal cursor
        parts.append(fragment)
        cursor += len(fragment)

    def instantiate(stencil, values):
        for chunk, field, _, _ in Formatter().parse(stencil):
            append(chunk)
            if field is not None:
                value, kind = values[field]
                positions[kind].append((cursor, cursor + len(value)))
                append(value)

    for slot in (record_order, record_order ^ 1):
        instantiate(template["record"], {
            "code": (code_words[slot ^ orientation], "record_codes"),
            "drawer": (aliases[slot], "record_drawers"),
        })
    instantiate(template["question"], {"drawer": (aliases[requested], "query_drawer")})
    bands = []
    for band in (layout, layout ^ 1):
        start = cursor
        if band == 0:
            instantiate(template["menu"], {
                "first": (code_words[mirror], "menu_codes"),
                "second": (code_words[mirror ^ 1], "menu_codes"),
            })
        else:
            append(template["neutral"])
        bands.append((start, cursor))
    append(template["prefill"])
    return "".join(parts), positions, bands


def cover(encoding, lo, hi):
    return tuple(i for i, (a, b) in enumerate(encoding.offsets) if a < hi and lo < b)


def encode_view(tok, config, aliases, codes, record_order, requested, orientation, mirror, layout):
    text, fields, bands = render(config["template"], aliases, codes, record_order, requested,
                                 orientation, mirror, layout)
    encoding = tok.encode(text, add_special_tokens=False)
    ids = tuple(encoding.ids)
    geo = config["geometry"]
    require(text.isascii() and len(ids) == geo["width"] and ids[0] == config["tokenizer"]["bos"]
            and ids.count(ids[0]) == 1, "exact-ascii-width-and-bos")
    each_band = (tuple(range(*geo["earlier_band"])), tuple(range(*geo["later_band"])))
    for (lo, hi), expected in zip(bands, each_band):
        span = cover(encoding, lo, hi)
        require(span == expected and encoding.offsets[span[0]][0] == lo
                and encoding.offsets[span[-1]][1] == hi, "whole-line-offset-tile")
        require(tuple(tok.encode(text[lo:hi], add_special_tokens=False).ids) ==
                tuple(ids[i] for i in expected), "standalone-native-fragment-token-identity")

    for name, shape in (("record_drawers", geo["record_drawer_token_pairs"]),
                        ("query_drawer", [geo["query_drawer_token_pair"]])):
        for (lo, hi), expected in zip(fields[name], shape):
            require(cover(encoding, lo, hi) == tuple(expected)
                    and encoding.offsets[expected[0]] == (lo, lo + 3)
                    and encoding.offsets[expected[1]] == (lo + 3, hi)
                    and text[lo + 3:hi] == geo["drawer_constant_tail"], "fresh-two-token-drawer")
    record_rows = tuple(geo["record_codes"])
    band_start = (geo["earlier_band"], geo["later_band"])[layout][0]
    menu_rows = tuple(band_start + i for i in geo["local_menu_codes"])
    for name, expected in (("record_codes", record_rows), ("menu_codes", menu_rows)):
        require(tuple(cover(encoding, lo, hi) for lo, hi in fields[name]) ==
                tuple((row,) for row in expected), "single-token-code-field-geometry")
        for (lo, hi), row in zip(fields[name], expected):
            a, b = encoding.offsets[row]
            require(a == lo - 1 and b == hi and text[a:lo] == " ", "exact-one-space-code-boundary")
    menu = tuple(ids[i] for i in menu_rows)
    require(len(set(menu)) == 2 and set(ids[i] for i in record_rows) == set(menu)
            and all(ids.count(item) == 2 for item in menu), "only-two-declared-code-carriers")
    for word, token_id in zip((codes[mirror], codes[mirror ^ 1]), menu):
        raw_suffix = config["template"]["continuation"] + word
        appended = tuple(tok.encode(text + raw_suffix, add_special_tokens=False).ids)
        require(appended == ids + (token_id,) and tok.decode([token_id]) == raw_suffix
                and token_id < config["tokenizer"]["bos"], "append-only-exact-two-code-readout")
    start_band = geo["earlier_band"][0]
    end_band = geo["later_band"][1]
    char_prefix, char_suffix = bands[0][0], bands[1][1]
    require(tuple(tok.encode(text[:char_prefix], add_special_tokens=False).ids) == ids[:start_band]
            and tuple(tok.encode(text[char_suffix:], add_special_tokens=False).ids) == ids[end_band:]
            and ids[geo["assistant_eot"]] == tok.token_to_id("<|eot_id|>")
            and geo["readout"] == len(ids) - 1, "unchanged-assistant-boundary-readout")
    truth_token = ids[record_rows[requested ^ record_order]]
    return text, ids, bands, menu, truth_token


def generic_check(tok, config, aliases, words):
    require(len(set(aliases)) == len(set(words)) == 2, "two-distinct-source-atoms")
    geo = config["geometry"]
    width = geo["width"]
    before, middle = geo["earlier_band"]
    _, after = geo["later_band"]
    for record_order in (0, 1):
        variants = {(q, w, m, lay): encode_view(tok, config, aliases, words, record_order, q, w, m, lay)
                    for q, w, m, lay in product((0, 1), repeat=4)}
        for q, w, mirror in product((0, 1), repeat=3):
            x, y = (variants[q, w, mirror, lay] for lay in (0, 1))
            left, right = x[1], y[1]
            require(left[:before] + left[after:] == right[:before] + right[after:]
                    and left[before:middle] == right[middle:after]
                    and left[middle:after] == right[before:middle]
                    and Counter(left) == Counter(right) and x[3:] == y[3:],
                    "exact-only-native-band-token-transposition")
            xtext, ytext = x[0], y[0]
            ((a, b), (_, c)), ((d, e), (_, f)) = x[2], y[2]
            require(xtext[:a] + xtext[c:] == ytext[:d] + ytext[f:]
                    and xtext[a:b] == ytext[e:f] and xtext[b:c] == ytext[d:e],
                    "exact-only-native-band-byte-transposition")
        for q, w, mirror, layout in product((0, 1), repeat=4):
            row = variants[q, w, mirror, layout]
            query = variants[q ^ 1, w, mirror, layout]
            world = variants[q, w ^ 1, mirror, layout]
            swap_menu = variants[q, w, mirror ^ 1, layout]
            require(len(row[1]) == width and changed(row[1], query[1]) == {geo["varying_query_token"]}
                    and changed(row[1], world[1]) == set(geo["record_codes"])
                    and row[4] != query[4] == world[4] and row[4] == swap_menu[4],
                    "only-declared-world-or-query-coordinates")
            start = (before, middle)[layout]
            require(changed(row[1], swap_menu[1]) == {start + i for i in geo["local_menu_codes"]}
                    and row[3] == swap_menu[3][::-1], "within-family-two-code-mirror")
    return 32


def direction_cells(x):
    early_menu, early_neutral, late_neutral, late_menu = map(Fraction, x)
    early = early_menu - early_neutral
    late = late_menu - late_neutral
    return early, late, (early + late) / 2, (early - late) / 2


def generated(role_root, token_root, parent_grade):
    cfg = json.loads(read_pin(HERE / "REGISTRATION_E631.json", REGISTRATION_SHA, 65_536))
    prior_aliases, prior_words = source_inventory(cfg, role_root, parent_grade)
    fixture_aliases = tuple(cfg["fixture"]["aliases"])
    fixture_codes = tuple(cfg["fixture"]["codes"])
    engine = tokenizer(cfg, token_root)
    tests = {"generic_crossover_views": generic_check(engine, cfg, fixture_aliases, fixture_codes)}
    roles = {}
    seen_aliases = set()
    seen_words = set()
    seen_token_ids = set()
    for role, shape in cfg["roles"].items():
        lo, hi = shape["prefix_inclusive"]
        aliases = tuple(str(j) + cfg["geometry"]["drawer_constant_tail"] for j in range(lo, hi + 1))
        words = shape["codes"]
        alias_ints = set(map(int, aliases))
        require(alias_ints.isdisjoint(prior_aliases | seen_aliases | set(map(int, fixture_aliases)))
                and set(words).isdisjoint(prior_words | seen_words | set(fixture_codes))
                and len(words) == len(set(words)) == 20
                and comb(len(aliases), 2) >= shape["families"] == shape["families_per_cell"] * 8,
                "new-unordered-pair-and-atom-capacity")
        aliases_views = sum(generic_check(engine, cfg, (alias, fixture_aliases[0]), fixture_codes)
                            for alias in aliases)
        code_views = sum(generic_check(engine, cfg, fixture_aliases, (word, fixture_codes[0]))
                         for word in words)
        code_ids = {tuple(engine.encode(" " + word, add_special_tokens=False).ids) for word in words}
        require(len(code_ids) == len(words) and all(len(i) == 1 for i in code_ids)
                and code_ids.isdisjoint(seen_token_ids), "single-token-role-code-disjointness")
        seen_aliases.update(alias_ints)
        seen_words.update(words)
        seen_token_ids.update(code_ids)
        roles[role] = {"aliases_individually_checked": len(aliases), "code_atoms_individually_checked": len(words),
                       "aliased_out_of_roster_views": aliases_views,
                       "code_out_of_roster_views": code_views,
                       "available_unordered_alias_pairs": comb(len(aliases), 2)}
    require(direction_cells((6, 1, 1, 6)) == (5, 5, 5, 0)
            and direction_cells((6, 1, 6, 1)) == (5, -5, 0, 5)
            and direction_cells((7, 1, 5, 3)) == (6, -2, 2, 4), "exact-factorial-algebra")
    try:
        broken = cfg | {"template": cfg["template"] | {"neutral": "Note: use plain text.\n"}}
        generic_check(engine, broken, fixture_aliases, fixture_codes)
    except ValueError as error:
        require(str(error) == "e631-exact-ascii-width-and-bos", "unequal-token-width-fixture")
    else:
        require(False, "must-reject-unequal-width")
    return {"study": cfg["study"], "scope": cfg["authorizations"]["preflight"],
            "registration_sha256": REGISTRATION_SHA, "older_reserved_aliases": len(prior_aliases),
            "older_reserved_code_words": len(prior_words), "compile_checks": tests, "roles": roles,
            "paired_factorial_rational_examples_passed": True,
            "no_actual_families_models_or_weights_opened": True}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("ancestor", "tokenizer", "e623-safe"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    safe = generated(args.ancestor, args.tokenizer, args.e623_safe)
    print(json.dumps(safe, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
