"""Exact answer-closed wire and receipt contract for the native opportunity census."""

from pathlib import Path
import math

import native_contract as old


WIRE = "kam-2wiki-native-write-opportunity-wire-v1"
WORKER = "kam-2wiki-native-write-opportunity-worker-v1"
TAPE = "kam-2wiki-native-write-opportunity-fit-bits-v1"
RESULT = "kam-2wiki-native-write-opportunity-result-v1"
PRIOR_HANDOFF = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
FAMILIES = 148
ADVANCE = 39
SEEDS, ARMS, LAYERS = old.SEEDS, old.ARMS, old.LAYERS
AGES = (64, 256)
STATES = tuple((arm, age) for arm in ARMS for age in AGES)
CELLS = len(STATES) * 2
STAGES = ("retained_both", "shared_background", "represented_full", "target_floor", "matched_norm", "matched_radial")
DIAGNOSTICS = {
    "target_over_native": (.01, None),
    "evidence_norm_over_target": (.95, 1.05),
    "null_norm_over_target": (.95, 1.05),
    "norm_gap_over_target": (0., .05),
    "radial_cosine_gap": (0., .10),
}
GUARDS = {
    "backbone_only": True,
    "vocabulary_guard_installed": True,
    "counterfactuals_local_only": True,
    "native_stock_anchors_exact": True,
    "width_extreme_capture_repeated_exactly": True,
    "observer_detach_replayed_exactly": True,
    "checkpoints_unchanged": True,
    "answers_opened": False,
    "answer_scores_computed": False,
}
HELPERS = {
    "native_contract": "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9",
    "run_native_forward": "bc6ce2498de2c29670ca681ae962d5a898291c594aa9f41d8db18b3abcd9db2b",
    "native_write_observation": "616cd7fcae4fccb5be8cef1acce57216758310a515ebeeecff31674ab4d51548",
    "route_observation": "b5935b9cbe688ff0c51dc22c1890063a2bbb0b72d36df65dc67c1a3c73a384ef",
    "fixed_support_read": "d8b58062e5664eab954fd220a7f3d4986fbf6fe40840f4dbb1f4397a6821ccc8",
    "even_intervention": "37d4d0a54a8bbec06e1f82a10c1af7f5fa4b6f549e42a5010609ba0ef455bc1b",
}
require = old.require


def is_pin(value):
    return type(value) is str and old.HEX.fullmatch(value) is not None


def check_stage(stage, protocol, protocol_pin, source_pin, entrypoints):
    """Validate the active implementation and independent protocol before worker admission."""
    old.owner_dir(stage)
    require(protocol.resolve() == stage.resolve() / "PROTOCOL.md", "expected the staged prospective document")
    old.signed(protocol, protocol_pin, bytes_out=False)
    manifest = old.signed(stage / "SOURCE.sha256", source_pin).decode("utf-8")
    seen = {}
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        require(is_pin(digest) and name == relative.as_posix() and not relative.is_absolute()
                and ".." not in relative.parts and name not in seen, "invalid source manifest member")
        seen[name] = digest
        require((stage / relative).resolve().is_relative_to(stage.resolve()), "source escaped owner stage")
        old.signed(stage / relative, digest, bytes_out=False)
    for path in (*entrypoints, Path(__file__), Path(old.__file__)):
        expected = path.resolve().relative_to(stage.resolve()).as_posix()
        require(expected in seen, "executing implementation is absent from source manifest")


def wire_rows(path, wire_pin, protocol_pin, *, families=FAMILIES):
    old.owner_dir(path.parent)
    value = old.read_json(path, wire_pin, private=True)
    return check_wire(value, protocol_pin, families=families)


def check_wire(value, protocol_pin, *, families=FAMILIES):
    require(type(value) is dict and set(value) == {
        "study", "protocol_sha256", "prior_handoff_sha256", "prior_wire_sha256", "prior_owner_sha256", "rows"
    } and value["study"] == WIRE and is_pin(protocol_pin) and value["protocol_sha256"] == protocol_pin
            and value["prior_handoff_sha256"] == PRIOR_HANDOFF
            and all(is_pin(value[key]) for key in ("prior_wire_sha256", "prior_owner_sha256"))
            and type(value["rows"]) is list and len(value["rows"]) == families, "invalid exact physical wire")
    identifiers, widths = [], []
    for row in value["rows"]:
        require(type(row) is dict and set(row) == {"id", "presentations"} and is_pin(row["id"])
                and type(row["presentations"]) is list and len(row["presentations"]) == 2, "invalid family or mirror shape")
        identifiers.append(row["id"])
        mirror_words = []
        for view in row["presentations"]:
            require(type(view) is dict and set(view) == {"tokens", "evidence", "same_article"}, "invalid source view fields")
            tokens = view["tokens"]
            require(type(tokens) is list and 2 * len(old.HEADER) < len(tokens) <= old.MAX_WIDTH
                    and tokens[:len(old.HEADER)] == old.HEADER and tokens[-7:] == [25759, 25, *old.SUFFIX]
                    and all(type(word) is int and 0 <= word < old.VOCAB_SIZE for word in tokens), "native prompt ABI drift")
            seen, source_words = set(), []
            for role in ("evidence", "same_article"):
                offsets = view[role]
                require(type(offsets) is list and len(offsets) >= 4
                        and all(type(i) is int and len(old.HEADER) <= i < len(tokens) - 7 for i in offsets)
                        and offsets == sorted(set(offsets)) and not seen.intersection(offsets), "invalid source-mask offsets")
                seen.update(offsets)
                source_words.append([tokens[i] for i in offsets])
            mirror_words.append(source_words)
            widths.append(len(tokens))
        first, second = row["presentations"]
        require(first["tokens"] != second["tokens"] and mirror_words[0] == mirror_words[1], "native mirror word drift")
    require(identifiers == sorted(set(identifiers)), "duplicate or unordered independent family IDs")
    return value, tuple(widths)


def expected_weights(authority, seed):
    return {arm: {str(age): authority["fits"][str(seed)][arm]["checkpoints"][str(age)] for age in AGES} for arm in ARMS}


def lineage(wire, wire_pin, protocol_pin, source_pin, authority, seed):
    return {"seed": seed, "protocol_sha256": protocol_pin, "source_manifest_sha256": source_pin, "wire_sha256": wire_pin,
            "prior_handoff_sha256": PRIOR_HANDOFF, "prior_wire_sha256": wire["prior_wire_sha256"],
            "prior_owner_sha256": wire["prior_owner_sha256"], "fit_authority_sha256": old.FIT_AUTHORITY_SHA256,
            "runtime_sha256": old.ARCHIVED_RUNTIME_SHA256, "runtime_revision": old.ARCHIVED_NATIVE_REVISION,
            "tokenizer_sha256": old.TOKENIZER_SHA256, "tokenizer_config_sha256": old.TOKENIZER_CONFIG_SHA256,
            "model": old.MODEL, "model_revision": old.REVISION, "precision": old.REFERENCE_PRECISION,
            "layers": list(LAYERS), "query_heads": old.HEADS, "top_k": old.TOP_K,
            "arms": list(ARMS), "ages": list(AGES), "checkpoint_sha256": expected_weights(authority, seed)}


def check_flags(flags):
    require(type(flags) is list and len(flags) == len(STAGES) and all(type(bit) is bool for bit in flags)
            and all(left or not right for left, right in zip(flags, flags[1:])), "nonmonotonic opportunity stages")


def nominated_site(sites):
    return next((layer for layer, flags in zip(LAYERS, sites, strict=True) if flags[-1]), None)


def summarize_bits(rows, ids):
    require(type(rows) is list and len(rows) == len(ids), "incomplete opportunity tape")
    by_site = {str(layer): dict.fromkeys(STAGES, 0) for layer in LAYERS}
    nomination = dict.fromkeys(map(str, LAYERS), 0)
    eligible, first_stage_count = set(), dict.fromkeys(STAGES, 0)
    for row, identifier in zip(rows, ids, strict=True):
        require(type(row) is dict and set(row) == {"id", "sites", "nominated_site"} and row["id"] == identifier
                and type(row["sites"]) is list and len(row["sites"]) == len(LAYERS), "opportunity tape changed family order")
        for layer, flags in zip(LAYERS, row["sites"], strict=True):
            check_flags(flags)
            for stage, bit in zip(STAGES, flags, strict=True):
                by_site[str(layer)][stage] += int(bit)
        for stage_index, stage in enumerate(STAGES):
            first_stage_count[stage] += any(flags[stage_index] for flags in row["sites"])
        nominated = nominated_site(row["sites"])
        require(old.canon(row["nominated_site"]) == old.canon(nominated), "wrong first passing site")
        if nominated is not None:
            nomination[str(nominated)] += 1
            eligible.add(identifier)
    return {"by_site": by_site, "any_site": first_stage_count, "nominated": nomination,
            "eligible_families": len(eligible)}, eligible


def check_metrics(metrics, admitted_sites):
    expected_count = CELLS * admitted_sites
    require(type(metrics) is dict and set(metrics) == set(DIAGNOSTICS), "wrong dose diagnostic keys")
    for name, bounds in DIAGNOSTICS.items():
        row = metrics[name]
        require(type(row) is dict and set(row) == {"count", "sum", "min", "max"}
                and type(row["count"]) is int and row["count"] == expected_count, "wrong diagnostic denominator")
        if expected_count == 0:
            require(row == {"count": 0, "sum": 0., "min": None, "max": None}, "empty diagnostic leaked data")
            continue
        numbers = (row["sum"], row["min"], row["max"])
        require(all(type(x) in (int, float) and math.isfinite(x) for x in numbers), "nonfinite diagnostic")
        total, smallest, largest = numbers
        low, high = bounds
        tolerance = 1e-12
        require(low - tolerance <= smallest <= largest and (high is None or largest <= high + tolerance)
                and expected_count * (smallest - tolerance) <= total <= expected_count * (largest + tolerance),
                "dose diagnostic is outside registered represented limits")


def check_canary(value, lineage_fields, widths):
    families = sorted({ordinal // 2 for ordinal in old.extreme_ordinals(widths)})
    tested = [widths[2 * i + mirror] for i in families for mirror in (0, 1)]
    must = {"study": WORKER, "phase": "canary", **lineage_fields, "families": 2, "presentations": 4,
            "widths": tested, "guards": GUARDS, "stock_passes": 2, "numerical_opportunities_exported": False}
    require(type(value) is dict and set(value) == set(must) | {"job_id"}
            and isinstance(value["job_id"], str) and old.JOB.fullmatch(value["job_id"])
            and all(old.canon(value[key]) == old.canon(expected) for key, expected in must.items()),
            "canary shape, native parity or lineage differs")
