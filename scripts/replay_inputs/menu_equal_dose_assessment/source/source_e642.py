"""Frozen E642 amended owner compiler, key-free worker ingest, and owner-only replay."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from e631 import tokenizer_canary_e631 as codec

HERE = Path(__file__).resolve().parent
STUDY = "kam-e642-menu-equal-dose-v1"
PROTOCOL = "396abab3556ad75facecab3cd82ed7d64d737db26652b4830ce2bcd72b1faa78"
REGISTRATION = "d20ce0d73257f47a15847ad5b0bb4c757ca50d66c195a81c02e3e440c0a9783a"
E632_GRADE = "409567af5fa5263877eacec4ccc6c8565bba7d020bb3ffd0a93e71b3816c24be"
E631_REGISTRATION = "119559671fbdc27e49ee80a7136a7814ad82efe902cef1de2b3c247aa72d26ee"
E631_PROTOCOL = "18113aeec10ac70f2c6b90cd8cd3984cf1e886daeb3eeea9beb4ac704b91a53e"
E632_STAGE = "507fdea8fef6a54175bc4e3831b72594c2915f01e1015ed06b0eed1d821386a0"
AMENDMENT = "b8e9da84a7fb14205acdb7b90b1b9b6137b3eb604f5da19e42df124a69787ec9"
POOL = "0bd063e1a3eb9eb4dc167447723ceb584d011732bb6c8421ab338259049b6762"
FIRST_QUALIFICATION = "d8db20f3f50787b22ed6b48e3407284972d848082338e8105a71fd0c81112f3a"
ATOMS = "969843288bf9d0f53b3cb8828827dda004c6bd33f126c4789225c992ef112496"
ROLES = {"commissioning": 64, "assessment": 128}
LAYOUTS = ("early", "late")
MIRRORS = ("base", "reverse")
QUERIES = ("factual", "alternate")
WORLDS = (0, 1)
WIDTH = 68
VIEWS = tuple(product(LAYOUTS, MIRRORS, QUERIES, WORLDS))
STRATA = tuple(product((0, 1), repeat=3))
SHA = re.compile(r"[0-9a-f]{64}\Z")
SOURCE_MANIFEST = "E642_SOURCE.sha256"
FILES = {
    "source_e642.py", "fixture_source_e642.py", "SOURCE_ABI_E642.md",
    "source-generated.safe.json", "TOKEN_ATOMS_E644.json", "e631/REGISTRATION_E631.json",
    "e631/tokenizer_canary_e631.py", "e631/PROSPECTIVE_E631.md",
    "REGISTRATION_E638.json", "PROSPECTIVE_E638.md", "SOURCE_AMENDMENT_E644.json",
    "CODE_POOL.json", "initial-qualification.safe.json",
}
WORKER_FILES = {"source.safe.json", "prompts.private.jsonl"}
OWNER_FILES = {"key.safe.json", "keys.private.jsonl"}
WORKER_FIELDS = {"family", "layout", "mirror", "query", "world", "tokens"}
ADDRESS_FIELDS = WORKER_FIELDS - {"tokens"}
OWNER_FIELDS = ADDRESS_FIELDS | {"target_token_id", "other_token_id", "stratum", "alias_pair", "code_words"}
PROMPT_CAP = 2 * 1024 * 1024
KEY_CAP = 2 * 1024 * 1024
TIMING_FIELDS = (
    "model_load_and_fixed_setup_s", "commissioning_capture_s", "technical_replay_s",
    "worst_edited_score_b8_s", "worst_compact_reduce_b8_s",
)


class Stop(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise Stop("e642-source-" + code)


def digest(data):
    return sha256(data).hexdigest()


def sealed(value):
    return type(value) is str and SHA.fullmatch(value) is not None


def wire(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("ascii")


def parse(raw):
    def unique(pairs):
        doc = dict(pairs)
        require(len(doc) == len(pairs), "no-duplicate-json-fields")
        return doc
    def nonfinite(_):
        raise Stop("e642-source-finite-json")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def fields(document, wanted, code, extras=False):
    require(type(document) is dict and (extras or set(document) == set(wanted))
            and set(wanted) <= set(document)
            and all(wire(document[k]) == wire(v) for k, v in wanted.items()), code)


def read(path, pin, cap, private=True):
    require(sealed(pin) and path.is_absolute() and path.parent == path.parent.resolve(strict=True),
            "canonical-pinned-file-path")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= cap and
                (not private or (info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600)),
                "bounded-owner-file-mode")
        raw = stream.read(cap + 1)
    require(len(raw) == info.st_size and digest(raw) == pin, "exact-input-fingerprint")
    return raw


def stage(source_pin):
    raw = read(HERE / SOURCE_MANIFEST, source_pin, 8192, private=False)
    members = {}
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split("  ", 1)
        require(name in FILES - members.keys(), "closed-source-manifest")
        read(HERE / name, pin, 131_072, private=False)
        members[name] = pin
    required = {
        "e631/REGISTRATION_E631.json": E631_REGISTRATION, "e631/PROSPECTIVE_E631.md": E631_PROTOCOL,
        "REGISTRATION_E638.json": REGISTRATION, "PROSPECTIVE_E638.md": PROTOCOL,
        "SOURCE_AMENDMENT_E644.json": AMENDMENT, "CODE_POOL.json": POOL,
        "initial-qualification.safe.json": FIRST_QUALIFICATION, "TOKEN_ATOMS_E644.json": ATOMS,
    }
    require(members.keys() == FILES and all(members[name] == pin for name, pin in required.items()),
            "complete-source-stage")
    return source_pin


def prospective():
    ancestor = parse(read(HERE / "e631/REGISTRATION_E631.json", E631_REGISTRATION, 65_536, private=False))
    prospect = parse(read(HERE / "REGISTRATION_E638.json", REGISTRATION, 65_536, private=False))
    amendment = parse(read(HERE / "SOURCE_AMENDMENT_E644.json", AMENDMENT, 65_536, private=False))
    require(amendment["registered_e638_sha256"] == REGISTRATION
            and amendment["registered_pool_sha256"] == POOL
            and amendment["first_qualification_sha256"] == FIRST_QUALIFICATION
            and amendment["commissioning_replacements"] == 7
            and amendment["commissioning_existing_codes_retained"] == 13
            and amendment["assessment_roster_unchanged"] is True
            and amendment["all_treatments_analysis_and_admission_fixed"] is True
            and amendment["family_hash_and_strata_unchanged"] is True
            and amendment["drawn_families"] is False and amendment["selection_uses_model"] is False,
            "exact-prospective-source-only-amendment")
    roles = {
        role: {
            "families": planned["families"], "families_per_cell": planned["families_per_stratum"],
            "prefix_inclusive": planned["prefix_inclusive"],
            "codes": amendment["commissioning_code_roster"] if role == "commissioning" else planned["code_roster"],
        }
        for role, planned in prospect["roles"].items()
    }
    require(len(set(roles["commissioning"]["codes"]) & set(prospect["roles"]["commissioning"]["code_roster"])) == 13,
            "exactly-seven-original-replacements")
    return ancestor | {"roles": roles}, ancestor, prospect


def static():
    config, _, _ = prospective()
    atoms = parse(read(HERE / "TOKEN_ATOMS_E644.json", ATOMS, 65_536, private=False))
    require(atoms["registration_sha256"] == REGISTRATION and atoms["source_amendment_sha256"] == AMENDMENT,
            "token-atom-registration")
    return config, atoms


def parent_gate(parent):
    require(parent.get("stage_sha256") == E632_STAGE and parent.get("role") == "assessment"
            and parent.get("status") == "assessment-graded" and parent.get("technical_pass") is True
            and parent.get("stock_pass") is True and parent.get("families") == 128
            and parent.get("classification") == "menu-following" and parent.get("keys_stayed_local") is True
            and parent.get("row_scores_or_targets_emitted") is False,
            "exact-positive-e632-parent")


def qualify_atoms(token_dir, prior_root, old_grade, prior_grade):
    config, frozen, prospect = prospective()
    parent_gate(parse(read(prior_grade, E632_GRADE, 262_144)))
    aliases_seen, surfaces_seen = codec.source_inventory(frozen, prior_root, old_grade)
    fixture_aliases, fixture_codes = tuple(frozen["fixture"]["aliases"]), tuple(frozen["fixture"]["codes"])
    aliases_seen.update(map(int, fixture_aliases))
    surfaces_seen.update(fixture_codes)
    tail = frozen["geometry"]["drawer_constant_tail"]
    for profile in frozen["roles"].values():
        lo, hi = profile["prefix_inclusive"]
        aliases_seen.update(int(str(p) + tail) for p in range(lo, hi + 1))
        surfaces_seen.update(profile["codes"])
    tok = codec.tokenizer(frozen, token_dir)

    def token(text):
        return tuple(tok.encode(text, add_special_tokens=False).ids)

    codes_seen = {codes[0] for word in surfaces_seen if len(codes := token(" " + word)) == 1}
    original_role = tuple(prospect["roles"]["commissioning"]["code_roster"])
    survivors = set(config["roles"]["commissioning"]["codes"]).intersection(original_role)
    rejected = set(original_role) - survivors
    require(len(rejected) == 7 and all(len(token(" " + word)) != 1 for word in rejected),
            "original-rejected-codes-remain-out-of-source")
    skeletons = {}
    for layout in LAYOUTS:
        li = LAYOUTS.index(layout)
        _, piece, _, _, _ = codec.encode_view(tok, frozen, fixture_aliases, fixture_codes, 0, 0, 0, 0, li)
        variable = {13, 17, 24, 28, 42, 48 + 7 * li, 50 + 7 * li}
        skeletons[layout] = [None if i in variable else x for i, x in enumerate(piece)]
    atom_groups = {}
    for role in ROLES:
        profile = config["roles"][role]
        lo, hi = profile["prefix_inclusive"]
        aliases = {str(p) + tail: token(str(p)) for p in range(lo, hi + 1)}
        words = {word: token(" " + word) for word in profile["codes"]}
        require(len(words) == 20 and len(set(words.values())) == 20
                and all(len(xs) == 1 for xs in [*aliases.values(), *words.values()])
                and len(set(aliases.values())) == len(aliases)
                and not aliases_seen.intersection(map(int, aliases))
                and not surfaces_seen.intersection(words)
                and not codes_seen.intersection(xs[0] for xs in words.values()),
                "all-current-source-atoms-disjoint-and-single-width")
        for alias in aliases:
            require(codec.generic_check(tok, frozen, (alias, fixture_aliases[0]), fixture_codes) == 32,
                    "every-alias-exact-tile")
        for word in words:
            require(codec.generic_check(tok, frozen, fixture_aliases, (word, fixture_codes[0])) == 32,
                    "every-code-exact-tile")
        aliases_seen.update(map(int, aliases))
        surfaces_seen.update(words)
        codes_seen.update(xs[0] for xs in words.values())
        atom_groups[role] = {"alias_prefix_ids": {k: v[0] for k, v in aliases.items()},
                             "code_token_ids": {k: v[0] for k, v in words.items()}}
    return {"registration_sha256": REGISTRATION, "source_amendment_sha256": AMENDMENT,
            "skeleton_by_layout": skeletons, "role_atoms": atom_groups}


def role_hash(tag, role, *parts):
    return digest("|".join(("kam-e638-family-source-v1", tag, role, *map(str, parts))).encode("ascii"))


def family_ids(role):
    require(role in ROLES, "registered-role")
    return tuple(role_hash("family", role, i) for i in range(ROLES[role]))


def roster_sha(families):
    return digest("".join(family + "\n" for family in families).encode("ascii"))


def draw_stubs(config, role):
    role_config = config["roles"][role]
    n = ROLES[role]
    each = role_config["families_per_cell"]
    require(role_config["families"] == n == len(STRATA) * each, "role-family-strata")
    lo, hi = role_config["prefix_inclusive"]
    tail = config["geometry"]["drawer_constant_tail"]
    aliases = [int(str(prefix) + tail) for prefix in range(lo, hi + 1)]
    pairs = sorted(combinations(aliases, 2), key=lambda pair: (role_hash("pair", role, *pair), pair))
    rank = sorted(range(n), key=lambda i: (role_hash("cell", role, i), i))
    strata = {i: STRATA[j // each] for j, i in enumerate(rank)}
    return [(ordinal, family, pairs[ordinal], strata[ordinal])
            for ordinal, family in enumerate(family_ids(role))]


def ordered_addresses(family):
    return ({"family": family, "layout": layout, "mirror": mirror, "query": query, "world": world}
            for layout, mirror, query, world in VIEWS)


def compile_family(tok, config, family, aliases, words, stratum):
    requested, record_order, orientation = stratum
    worker = []
    owner = []
    for index, address in enumerate(ordered_addresses(family)):
        coordinates = VIEWS[index]
        l, m, q = (LAYOUTS.index(coordinates[0]), MIRRORS.index(coordinates[1]), QUERIES.index(coordinates[2]))
        world = coordinates[3]
        _, token_ids, _, menu_ids, truth = codec.encode_view(
            tok, config, tuple(map(str, aliases)), words, record_order, requested ^ q,
            orientation ^ world, m, l,
        )
        require(truth in menu_ids and len(set(menu_ids)) == 2, "typed-two-code-owner-membership")
        other = menu_ids[0] if truth == menu_ids[1] else menu_ids[1]
        worker.append(address | {"tokens": list(token_ids)})
        owner.append(address | {"target_token_id": truth, "other_token_id": other,
                                "stratum": list(stratum), "alias_pair": list(aliases), "code_words": list(words)})
    return worker, owner


def compile_role(tok, config, atoms, role):
    worker = []
    owner = []
    for ordinal, family, aliases, stratum in draw_stubs(config, role):
        words = config["roles"][role]["codes"]
        ranked = sorted(words, key=lambda word: (role_hash("code", role, ordinal, word), word))
        for pair in combinations(ranked, 2):
            try:
                rows, keys = compile_family(tok, config, family, aliases, pair, stratum)
            except ValueError as error:
                last = str(error)
                require(last.startswith("e631-") or last.startswith("e642-source-"),
                        "expected-code-representation-rejection")
                continue
            worker.extend(rows)
            owner.extend(keys)
            break
        else:
            raise Stop("e642-source-frozen-code-priority-exhausted")
    check_worker_rows(worker, family_ids(role), atoms["skeleton_by_layout"], atoms["role_atoms"][role])
    return worker, owner


def token_diff(first, second, expected):
    return {i for i, (a, b) in enumerate(zip(first, second)) if a != b} == expected


def check_worker_rows(rows, families, skeletons, role_atoms):
    require(len(rows) == 16 * len(families) and len(set(families)) == len(families),
            "family-widget-complete-shape")
    code_roster = set(role_atoms["code_token_ids"].values())
    alias_roster = set(role_atoms["alias_prefix_ids"].values())
    menu_coords = {"early": (48, 50), "late": (55, 57)}
    unique_tokens = set()
    for ordinal, family in enumerate(families):
        current = rows[16 * ordinal:16 * (ordinal + 1)]
        for row, address in zip(current, ordered_addresses(family), strict=True):
            require(type(row) is dict and set(row) == WORKER_FIELDS, "worker-exact-row-no-owner-keys")
            fields({k: row[k] for k in ADDRESS_FIELDS}, address, "exact-blind-physical-order")
            ids = row["tokens"]
            require(type(ids) is list and len(ids) == WIDTH
                    and all(type(value) is int and 0 <= value < 128256 for value in ids)
                    and tuple(ids) not in unique_tokens, "unique-finite-token-only-row")
            unique_tokens.add(tuple(ids))
            layout = row["layout"]
            structure = skeletons[layout]
            require(all(expected is None or ids[i] == expected for i, expected in enumerate(structure)),
                    "exact-layout-token-skeleton")
            menus = {ids[i] for i in menu_coords[layout]}
            records = {ids[13], ids[24]}
            drawers = {ids[17], ids[28]}
            require(len(menus) == 2 and menus == records <= code_roster and
                    all(ids.count(token) == 2 for token in menus), "exact-visible-menu-carriers")
            require(len(drawers) == 2 and drawers <= alias_roster and ids[42] in drawers,
                    "exact-visible-source-drawer-geometry")
        lookup = dict(zip(VIEWS, (r["tokens"] for r in current), strict=True))
        for layout, mirror, query, world in VIEWS:
            base = lookup[layout, mirror, query, world]
            alt = lookup[layout, mirror, QUERIES[QUERIES.index(query) ^ 1], world]
            other_world = lookup[layout, mirror, query, world ^ 1]
            reversed_menu = lookup[layout, MIRRORS[MIRRORS.index(mirror) ^ 1], query, world]
            shifted = lookup[LAYOUTS[LAYOUTS.index(layout) ^ 1], mirror, query, world]
            require(token_diff(base, alt, {42}) and token_diff(base, other_world, {13, 24})
                    and (base[13], base[24]) == (other_world[24], other_world[13]),
                    "exact-query-and-world-bit-geometry")
            first, second = menu_coords[layout]
            require(token_diff(base, reversed_menu, {first, second})
                    and (base[first], base[second]) == (reversed_menu[second], reversed_menu[first]),
                    "exact-menu-mirror-token-geometry")
            require(base[:45] == shifted[:45] and base[59:] == shifted[59:]
                    and base[45:52] == shifted[52:59] and base[52:59] == shifted[45:52],
                    "exact-native-band-token-transposition")


def b8_groups(rows):
    require(len(rows) % 8 == 0, "whole-physical-b8")
    return tuple(tuple(rows[i:i + 8]) for i in range(0, len(rows), 8))


def check_projection(timing):
    require(type(timing) is dict and set(timing) == set(TIMING_FIELDS)
            and all(type(value) in (float, int) and math.isfinite(value) and value > 0
                    for value in timing.values()), "finite-complete-commission-clock")
    load, capture, tech, edited, compact = (timing[key] for key in TIMING_FIELDS)
    return 1.25 * (load + 2 * capture + tech + 1792 * (edited + compact))


def positive_commission(document, stage_sha256, source_sha256):
    fields(document, {
        "study": STUDY, "role": "commissioning", "status": "commissioning-graded",
        "stage_sha256": stage_sha256, "source_sha256": source_sha256,
        "protocol_sha256": PROTOCOL, "registration_sha256": REGISTRATION, "e632_grade_sha256": E632_GRADE,
        "families": 64, "views": 1024, "stock_floor": 48, "stock_pass": True, "complete": True,
        "technical_pass": True, "assessment_engineering_fit": True, "keys_stayed_local": True,
        "match_engagement_passed": True,
        "complete_compact_inputs_authenticated_before_key": True, "row_scores_or_targets_emitted": False,
        "roster_sha256": roster_sha(family_ids("commissioning")),
    }, "exact-positive-commissioning-scope", extras=True)
    hit = document.get("stock_strict_both_layout_all_sixteen")
    require(type(hit) is int and 48 <= hit <= 64 and
            all(sealed(document.get(key)) for key in
                ("worker_receipt_sha256", "owner_receipt_sha256", "menu_logits_sha256", "prompt_sha256",
                 "technical_sha256", "score_sha256", "source_stratum_order_sha256")),
            "complete-commissioning-competence-and-custody")
    projected = document.get("assessment_projected_seconds")
    clocks = document.get("engineering_timing")
    require(type(projected) in (int, float) and projected == check_projection(clocks)
            and 0 < projected < 1800, "positive-finite-assessment-engineering")
    times = document.get("matching_timing")
    require(type(times) is dict and set(times) == {"measured_total_s", "max_family_s", "projected_assessment_matching_s"}
            and all(type(v) is float and math.isfinite(v) and v > 0 for v in times.values())
            and times["projected_assessment_matching_s"] == 128 * times["max_family_s"]
            and times["projected_assessment_matching_s"] <= 2 * clocks["commissioning_capture_s"]
            and times["measured_total_s"] <= 64 * times["max_family_s"] * (1 + 1e-12),
            "checked-commissioning-match-clock")
    return True


def scope_gate(role, *, stage_sha256, source_sha256, commissioning_grade=None,
               commissioning_grade_sha256=None):
    require(role in ROLES and sealed(stage_sha256) and sealed(source_sha256), "frozen-role-and-stage")
    if role == "commissioning":
        require(commissioning_grade is None and commissioning_grade_sha256 is None,
                "commissioning-cannot-read-assessment-input")
        return None
    require(isinstance(commissioning_grade, Path) and sealed(commissioning_grade_sha256),
            "assessment-needs-external-commissioning-pin")
    grade = parse(read(commissioning_grade, commissioning_grade_sha256, 262_144))
    positive_commission(grade, stage_sha256, source_sha256)
    return commissioning_grade_sha256


def authorization(path, authorization_sha256, role, stage_sha256, source_sha256, commission_sha):
    document = parse(read(path, authorization_sha256, 8192))
    fields(document, {
        "study": STUDY, "status": "owner-authorized-e642-source-role", "role": role,
        "stage_sha256": stage_sha256, "source_sha256": source_sha256, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e632_grade_sha256": E632_GRADE,
        "commissioning_grade_sha256": commission_sha, "allow_role_materialization": True,
    }, "exact-separate-owner-role-authorization")
    return authorization_sha256


def worker_receipt(role, stage_pin, source_pin, commission_pin, auth_pin, prompt):
    return {
        "study": STUDY, "status": "sealed-e642-blind-role", "role": role,
        "stage_sha256": stage_pin, "source_sha256": source_pin, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e632_grade_sha256": E632_GRADE,
        "commissioning_grade_sha256": commission_pin, "authorization_sha256": auth_pin,
        "family_roster_sha256": roster_sha(family_ids(role)), "prompt_sha256": digest(prompt),
        "prompt_bytes": len(prompt), "families": ROLES[role], "families_per_stratum": ROLES[role] // 8,
        "views": 16 * ROLES[role], "width": WIDTH, "layout_order": list(LAYOUTS),
        "mirror_order": list(MIRRORS), "query_order": list(QUERIES), "world_order": list(WORLDS),
        "tokens_only": True, "worker_key_present": False, "full_source_qualified": True,
        "physical_execution_at_materialization": False,
    }


def owner_receipt(worker, worker_pin, key):
    return worker | {
        "status": "sealed-e642-owner-role", "worker_receipt_sha256": worker_pin,
        "keys_sha256": digest(key), "keys_bytes": len(key), "allowed_worker_input": False,
    }


def directory(path, expected):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir()
            and stat.S_IMODE(path.stat().st_mode) == 0o700 and path.stat().st_uid == os.geteuid()
            and {p.name for p in path.iterdir()} == expected, "exact-closed-owner-directory-entries")


def decode_jsonl(raw, expected_count):
    require(raw.endswith(b"\n"), "exact-jsonl-newline")
    lines = raw.split(b"\n")[:-1]
    require(len(lines) == expected_count and all(0 < len(line) <= 4096 for line in lines),
            "exact-bounded-jsonl-rows")
    rows = [parse(line) for line in lines]
    require(b"".join(wire(row) for row in rows) == raw, "exact-canonical-jsonl")
    return rows


def load_worker(worker, worker_sha256, *, stage_sha256, role, commissioning_grade_sha256=None):
    require(role in ROLES and sealed(stage_sha256) and
            (commissioning_grade_sha256 is None if role == "commissioning" else sealed(commissioning_grade_sha256)),
            "strict-worker-role-gate")
    directory(worker, WORKER_FILES)
    receipt = parse(read(worker / "source.safe.json", worker_sha256, 16_384))
    require(type(receipt) is dict and all(sealed(receipt.get(key)) for key in
            ("source_sha256", "prompt_sha256", "authorization_sha256", "family_roster_sha256"))
            and type(receipt.get("prompt_bytes")) is int and 0 < receipt["prompt_bytes"] <= PROMPT_CAP,
            "bounded-worker-receipt-field-types")
    source_pin = stage(receipt["source_sha256"])
    raw = read(worker / "prompts.private.jsonl", receipt["prompt_sha256"], PROMPT_CAP)
    wanted = worker_receipt(role, stage_sha256, source_pin, commissioning_grade_sha256,
                            receipt["authorization_sha256"], raw)
    fields(receipt, wanted, "exact-blind-worker-receipt")
    rows = decode_jsonl(raw, wanted["views"])
    _, atoms = static()
    check_worker_rows(rows, family_ids(role), atoms["skeleton_by_layout"], atoms["role_atoms"][role])
    return receipt, rows


def load_owner(owner, owner_sha256, worker_receipt, worker_sha256, worker_rows, *, tokenizer_dir):
    require(digest(wire(worker_receipt)) == worker_sha256 and
            digest(b"".join(wire(row) for row in worker_rows)) == worker_receipt["prompt_sha256"],
            "owner-authenticates-pinned-worker-first")
    directory(owner, OWNER_FILES)
    receipt = parse(read(owner / "key.safe.json", owner_sha256, 16_384))
    require(type(receipt) is dict and sealed(receipt.get("keys_sha256"))
            and type(receipt.get("keys_bytes")) is int and 0 < receipt["keys_bytes"] <= KEY_CAP,
            "bounded-owner-receipt-fields")
    raw = read(owner / "keys.private.jsonl", receipt["keys_sha256"], KEY_CAP)
    fields(receipt, owner_receipt(worker_receipt, worker_sha256, raw), "exact-owner-sidecar-receipt")
    rows = decode_jsonl(raw, worker_receipt["views"])
    require(all(type(row) is dict and set(row) == OWNER_FIELDS for row in rows), "exact-owner-row-fields")
    config, atoms = static()
    tok = codec.tokenizer(config, tokenizer_dir)
    rerendered, regenerated = compile_role(tok, config, atoms, worker_receipt["role"])
    require(wire(rerendered) == wire(worker_rows) and wire(regenerated) == wire(rows),
            "exact-complete-role-draw-and-owner-answer-attestation")
    return receipt, rows


def write(path, data):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def write_role(output, receipt, worker_rows, labels):
    require(output.is_absolute() and output.parent.resolve(strict=True) == output.parent
            and not output.exists() and not output.is_symlink(), "fresh-local-role-directory")
    parent_stat = output.parent.stat()
    require(parent_stat.st_uid == os.geteuid() and stat.S_IMODE(parent_stat.st_mode) == 0o700,
            "owner-only-role-parent")
    root = Path(tempfile.mkdtemp(prefix=".e642-source-", dir=output.parent))
    claimed = False
    succeeded = False
    try:
        blind, owner = root / "worker", root / "owner"
        blind.mkdir(mode=0o700)
        owner.mkdir(mode=0o700)
        worker_body = b"".join(map(wire, worker_rows))
        label_body = b"".join(map(wire, labels))
        require(0 < len(worker_body) <= PROMPT_CAP and 0 < len(label_body) <= KEY_CAP
                and receipt["prompt_sha256"] == digest(worker_body), "bounded-complete-role-carriers")
        worker_safe = wire(receipt)
        owner_safe = wire(owner_receipt(receipt, digest(worker_safe), label_body))
        write(blind / "prompts.private.jsonl", worker_body)
        write(blind / "source.safe.json", worker_safe)
        write(owner / "keys.private.jsonl", label_body)
        write(owner / "key.safe.json", owner_safe)
        output.mkdir(mode=0o700)
        claimed = True
        os.replace(root, output)
        succeeded = True
        return digest(worker_safe), digest(owner_safe)
    finally:
        if not succeeded:
            shutil.rmtree(root)
            if claimed:
                output.rmdir()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=ROLES)
    for name in ("stage-sha256", "source-sha256", "authorization-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "ancestor", "tokenizer", "e623-safe", "e632-safe", "authorization"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--commissioning-grade", type=Path)
    parser.add_argument("--commissioning-grade-sha256")
    args = parser.parse_args()
    try:
        source_pin = stage(args.source_sha256)
        commission = scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=source_pin,
                                commissioning_grade=args.commissioning_grade,
                                commissioning_grade_sha256=args.commissioning_grade_sha256)
        auth = authorization(args.authorization, args.authorization_sha256, args.role,
                             args.stage_sha256, source_pin, commission)
        config, atoms = static()
        require(wire(qualify_atoms(args.tokenizer, args.ancestor, args.e623_safe, args.e632_safe)) == wire(atoms),
                "owner-recomputed-all-tokens-and-disjointness")
        token = codec.tokenizer(config, args.tokenizer)
        worker, labels = compile_role(token, config, atoms, args.role)
        body = b"".join(map(wire, worker))
        receipt = worker_receipt(args.role, args.stage_sha256, source_pin, commission, auth, body)
        worker_pin, owner_pin = write_role(args.output, receipt, worker, labels)
        print(wire({"worker_receipt_sha256": worker_pin, "owner_receipt_sha256": owner_pin}).decode(), end="")
    except (ValueError, TypeError, OSError, KeyError, AttributeError, IndexError) as error:
        message = str(error)
        raise SystemExit(message if re.fullmatch(r"e(?:631|642)-(?:source-)?[a-z0-9-]+", message)
                         else "e642-source-fail-closed") from None


if __name__ == "__main__":
    main()
