"""Replay the 2Wiki source audit and seal a separate owner-local evaluation panel."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import json
import math
import os
from pathlib import Path
import stat
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType, SimpleNamespace

import panel_exposure as exposure


STUDY = "kam-2wiki-native-forward-source-preflight-v1"
SELECTION_STUDY = "kam-2wiki-native-forward-selection-lock-v1"
WIRE_STUDY = "kam-2wiki-native-forward-wire-v1"
KEY_STUDY = "kam-2wiki-native-forward-owner-v1"
RELEASE_STUDY = "kam-2wiki-native-forward-handoff-v1"
SELECT_SALT = "kam-2wiki-unlinked-native-forward-v1:select:"
PRECISION_PIN = "e585d8c98b7ad40879d6a4f84dbb493bdc9c8188d7b9d5ba0f950eb148dac9bf"
ARCHIVE_NULL_PIN = "d6c2d25fea737ffd6cca11e252094cda2f18962e43e78652741e279b43deb4a9"
RENDER_RUNNER_PIN = "5cec4ea5c33ba47516bcaabd1fe112f5e7e2aa27373e0db1bde3781519c62b99"
RENDER_RECEIPT_PIN = "4cb98729a1d682541661cf74d511650683d42b08067e77a66c5bd3d0eafbc41d"
NATIVE_RENDERER_PIN = "f887d04cb4eeb3c241c3327d4029d1217cc61f5c5317d2467949f47b5091865e"
FIT_HELPER_PIN = "2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131"
SPANS = ("gold", "foil", "null")
COHORTS = ("linked", "unlinked")
CAPACITY = {"linked": 19, "unlinked": 148}
WHOLLY_NORMALIZED_ONLY = "exclude_full_normalized_corpus_hits"
WHOLLY_NORMALIZED_AND_ISSUED = "exclude_full_normalized_corpus_or_whole_issued_sentence_hits"
POLICIES = (WHOLLY_NORMALIZED_ONLY, WHOLLY_NORMALIZED_AND_ISSUED)
HEADER, SUFFIX = (128000, 128006, 882, 128007, 271), (128009, 128006, 78191, 128007, 271)
CANON = dict(sort_keys=True, separators=(",", ":"), allow_nan=False)
require = exposure.require


def packed(value):
    return json.dumps(value, **CANON).encode() + b"\n"


def stamp(data):
    return sha256(data).hexdigest()


def pinned(path, expected):
    require(path.is_file() and not path.is_symlink(), "expected a regular pinned file")
    data = path.read_bytes()
    require(stamp(data) == expected, "a pinned authority differs")
    return data


def module(name, file, source):
    require(name not in sys.modules, "a stage module is already loaded")
    value = ModuleType(name)
    value.__file__ = str(file)
    sys.modules[name] = value
    try:
        exec(compile(source, str(file), "exec"), value.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return value


def projection(source):
    """Expose intermediates without changing any pinned renderer branch or rank."""
    edits = (
        ("def qualify(tokenizer, native_row, selected_titles, cohort):",
         "def qualify(tokenizer, native_row, selected_titles, cohort, payload):"),
        ("question, make_geometry, rendered_sentence):",
         "question, make_geometry, rendered_sentence, payload):"),
        ("question, make_geometry, rendered_sentence)\n",
         "question, make_geometry, rendered_sentence, payload)\n"),
        ("    rank, count, rendered_gap = min(possible)\n",
         "    rank, count, rendered_gap = min(possible)\n"
         "    payload['null'] = (rank[3], make_geometry('gold', rank[3])[1], rendered_sentence(rank[3]))\n"),
        ('    return outcome("matched_null", gold_count, foil_count, **selected)\n',
         "    payload.update(words=order_words,\n"
         "                   gold=(gold_idx, gold_offsets, rendered_sentence(gold_idx)),\n"
         "                   foil=(foil_idx, foil_offsets, visible_sentence(documents['foil'], bounds['foil'][foil_idx])))\n"
         '    return outcome("matched_null", gold_count, foil_count, **selected)\n'),
    )
    source = source.decode()
    for original, enriched in edits:
        require(source.count(original) == 1, "native renderer payload boundary differs")
        source = source.replace(original, enriched)
    return source


def check_geometry(qualified, payload):
    if not qualified.null_pass:
        require(not payload, "unqualified source row produced a private payload")
        return None
    require(set(payload) == {"words", *SPANS} and set(payload["words"]) == {0, 1},
            "mirrored native payload is incomplete")
    words = tuple(tuple(payload["words"][i]) for i in (0, 1))
    masks, visible, source_indices = {}, {}, {}
    for role in SPANS:
        source_index, positions, sentence = payload[role]
        width = getattr(qualified, role + "_tokens")
        require(type(source_index) is int and source_index >= 0 and width >= 4
                and len(positions) == 2 and isinstance(sentence, str) and bool(sentence.strip()),
                "invalid selected source sentence geometry")
        masks[role] = tuple(tuple(positions[i]) for i in (0, 1))
        visible[role], source_indices[role] = sentence, source_index
    require(source_indices["gold"] != source_indices["null"], "gold and null share a source sentence")
    for i in (0, 1):
        row = words[i]
        require(row[:5] == HEADER and row[-5:] == SUFFIX,
                "native prompt boundary differs")
        all_positions = []
        for role in SPANS:
            mask = masks[role][i]
            require(len(mask) == getattr(qualified, role + "_tokens") and tuple(sorted(set(mask))) == mask
                    and all(type(j) is int and len(HEADER) <= j < len(row) - len(SUFFIX) for j in mask),
                    "token mask is not an exact ordered causal prefix subset")
            all_positions.extend(mask)
        require(len(set(all_positions)) == len(all_positions), "native sentence masks overlap")
    for role in SPANS:
        require(tuple(words[0][i] for i in masks[role][0]) == tuple(words[1][i] for i in masks[role][1]),
                "mirror token payload differs")
    return {"words": words, "masks": masks, "visible": visible}


def replay(args, modules):
    runner = module("panel_render_runner", args.render_runner, pinned(args.render_runner, RENDER_RUNNER_PIN))
    modules.callback(sys.modules.pop, "panel_render_runner")
    archived = pinned(args.render_receipt, RENDER_RECEIPT_PIN)
    receipt = json.loads(archived)
    require(receipt["study"] == runner.STUDY and receipt["models_run"] is False
            and receipt["case_or_roster_exported"] is False and receipt["byte_identical_original_source_replay"] is True
            and receipt["renderer_sha256"] == NATIVE_RENDERER_PIN and receipt["implementation_sha256"] == RENDER_RUNNER_PIN,
            "original renderer receipt does not authorize stage reuse")
    pinned(args.render_protocol, receipt["protocol_sha256"])
    first = runner.pinned(args.source_receipt, runner.FIRST_RECEIPT_PIN)
    source_receipt = json.loads(first)
    source = runner.load_verified(args.source_driver, runner.FIRST_DRIVER_PIN, "panel_source_driver")
    modules.callback(sys.modules.pop, "panel_source_driver")
    first_args = Namespace(repo=args.repo, train=args.train, dev=args.dev, old_receipt=args.old_receipt,
                           old_reservations=args.old_reservations, supplement=args.supplement, protocol=args.source_protocol,
                           protocol_sha256=source_receipt["protocol_sha256"],
                           old_reservations_sha256=source_receipt["old_reservations_sha256"],
                           supplement_sha256=source_receipt["supplement_sha256"])
    admitted, graph = runner.replay_first(source, first_args, first)
    all_rows = tuple(admitted)

    for helper, digest in runner.RENDER_HELPERS.items():
        folder = args.renderer.parent if helper == "development_spans" else args.repo / "scripts/replay_inputs/live_token_even_route"
        runner.load_verified(folder / (helper + ".py"), digest, helper)
        modules.callback(sys.modules.pop, helper)
    native = pinned(args.renderer, NATIVE_RENDERER_PIN)
    normal = module("panel_renderer", args.renderer, native)
    modules.callback(sys.modules.pop, "panel_renderer")
    projected = module("panel_renderer_projected", args.renderer, projection(native))
    modules.callback(sys.modules.pop, "panel_renderer_projected")
    pinned(args.tokenizer_dir / "tokenizer.json", runner.TOKENIZER_PIN)
    pinned(args.tokenizer_dir / "tokenizer_config.json", runner.TOKENIZER_CONFIG_PIN)
    tokenizer = normal.load_tokenizer(args.tokenizer_dir)

    matched, current = {}, 0

    def render(tokenizer, row, titles, cohort):
        nonlocal current
        require(row is all_rows[current][0], "render replay reordered owner rows")
        extra = {}
        stock = normal.qualify(tokenizer, row, titles, cohort)
        alternate = projected.qualify(tokenizer, row, titles, cohort, extra)
        require(vars(stock) == vars(alternate), "payload projection changed a pinned render outcome")
        geometry = check_geometry(stock, extra)
        if geometry is not None:
            matched[current] = geometry
        current += 1
        return stock

    measured = runner.measure(source, SimpleNamespace(qualify=render), tokenizer, admitted, graph)
    require(all(measured[key] == receipt[key] for key in measured)
            and current == len(all_rows) and len(matched) == 194,
            "exact source render-receipt quantities did not reproduce")
    return all_rows, graph, matched, tokenizer


def required_families(archive):
    calibrated = archive["variance_and_planning"]["by_cohort"]["unlinked"]
    sd = 100 * calibrated["empirical_family_sd"]
    require(archive["case_records_exported"] is False and archive["held_input_opened"] is False
            and archive["new_inference_run"] is False and archive["independent_null_replicas_exact"] is True
            and archive["original_archive_margin_words_exact"] is True and math.isfinite(sd) and sd > 0
            and type(calibrated["families"]) is int and calibrated["families"] > 1,
            "archive precision grade is unverified or degenerate")
    targets = {f"{target:.2f}": {"nominal": math.ceil((2.801585 * sd / target) ** 2),
                               "inflated": math.ceil((2.801585 * 1.25 * sd / target) ** 2)}
               for target in (.10, .25, .50)}
    return {"archive_unlinked_families": calibrated["families"], "archive_unlinked_sd_pp": sd,
            "target_pp": .25, "required_unlinked": targets["0.25"]["inflated"], "families_by_target_pp": targets}


def components(rows, graph, matched, normalized_hits, token_hits, policy):
    require(policy in POLICIES and len(graph.parents) == len(rows), "invalid component selection scope")
    normalized_roots = {graph.root(hit[0]) for hit in normalized_hits}
    token_roots = {graph.root(hit[0]) for hit in token_hits}
    excluded_roots = normalized_roots | token_roots if policy == WHOLLY_NORMALIZED_AND_ISSUED else normalized_roots
    ids = [row["id"] for row, *_ in rows]
    require(len(ids) == len(set(ids)), "publisher candidates have duplicate identities")
    choices, initial, exclusion = defaultdict(list), Counter(), Counter()
    for index in matched:
        root = graph.root(index)
        bits = graph.cohorts[root]
        cohort = rows[index][2]
        expected = 1 if cohort == "linked" else 2
        require(bits & expected and cohort in COHORTS, "original component and frozen stratum differ")
        if bits == 3:
            exclusion["mixed_rows"] += 1
            continue
        initial.setdefault(root, cohort)
        if root in excluded_roots:
            exclusion["exposed_rows"] += 1
            continue
        choices[root].append(index)
    require(set(choices) <= set(initial), "selection introduced an unknown original component")
    selected = {root: min(indices, key=lambda i: (stamp((SELECT_SALT + ids[i]).encode()), ids[i]))
                for root, indices in choices.items()}
    initial_counts = Counter(initial.values())
    chosen_counts = Counter(rows[i][2] for i in selected.values())
    return selected, {"pure_components_before_audit": {key: initial_counts[key] for key in COHORTS},
                      "pure_components_after_audit": {key: chosen_counts[key] for key in COHORTS},
                      "row_exclusions": dict(sorted(exclusion.items())),
                      "components_with_normalized_hits": len(normalized_roots),
                      "components_with_token_diagnostic_hits": len(token_roots)}


def candidate_commitment(secret, rows, graph, matched, normal, token):
    # Never commit public identity hashes one-by-one, or store the candidate rows.
    candidates = [{"publisher_id": row["id"], "original_component": graph.root(i), "cohort": cohort}
                  for i, (row, _, cohort, _) in enumerate(rows)]
    digest = hmac.new(secret, b"kam-2wiki-native-forward-v1:candidate-graph-and-evidence:", "sha256")
    digest.update(packed(candidates))
    digest.update(packed(matched))
    digest.update(packed(sorted(normal)))
    digest.update(packed(sorted(token)))
    return digest.hexdigest()


def run_preflight(args, secret):
    require(os.environ.get("PYTHONHASHSEED") == "0", "original deterministic source ranking requires PYTHONHASHSEED=0")
    pinned(args.precision_protocol, PRECISION_PIN)
    forecast = required_families(json.loads(pinned(args.archive_null, ARCHIVE_NULL_PIN)))
    require(forecast["required_unlinked"] <= CAPACITY["unlinked"], "archive precision gate exceeds the source ceiling")
    with ExitStack() as modules:
        rows, graph, matched, tokenizer = replay(args, modules)
        normalized_hits, corpus = exposure.exact_source_matches(args.fit_root / "corpus", rows)
        app = module("panel_fit_layout", args.fit_helper, pinned(args.fit_helper, FIT_HELPER_PIN))
        modules.callback(sys.modules.pop, "panel_fit_layout")
        streams, plans, width, fit = exposure.read_fit_windows(app, args.fit_root, args.fit_work, args.fit_authority)
        token_hits, token = exposure.exact_rendered_sentence_matches(tokenizer, matched, streams, plans, width)
    require(token["issued_windows_scanned"] == fit["issued_windows"] and token["row_role_coverage"] == len(SPANS) * len(matched),
            "whole-sentence exact-token diagnostics have incomplete registered coverage")
    policies = {}
    for policy in POLICIES:
        _, capacity = components(rows, graph, matched, normalized_hits, token_hits, policy)
        require(capacity["pure_components_before_audit"] == CAPACITY, "original pure-component ceilings differ")
        policies[policy] = capacity

    def counts_by(hits, columns):
        buckets = [Counter(hit[column] for hit in hits) for column in columns]
        return [dict(sorted(bucket.items())) for bucket in buckets]

    result = {"study": STUDY, "precision_protocol_sha256": PRECISION_PIN, "archive_null_sha256": ARCHIVE_NULL_PIN,
              "original_render_receipt_sha256": RENDER_RECEIPT_PIN,
              "fit_helper_sha256": FIT_HELPER_PIN, "forecast": forecast, "rows_audited": len(rows),
              "rendered_and_matched_rows": len(matched), "initial_component_ceiling": CAPACITY,
              "normalized_text": {"rule": exposure.TEXT_POLICY, "coverage": corpus, "matched_row_count": len({h[0] for h in normalized_hits}),
                                  "matches_by_field_and_by_domain": counts_by(normalized_hits, (1, 2))},
              "issued_exact_sentence": {"rule": exposure.TOKEN_POLICY, "fit": fit, "coverage": token,
                                        "matched_row_count": len({h[0] for h in token_hits}),
                                        "matches_by_span_and_by_domain": counts_by(token_hits, (1, 3))},
              "hypothetical_exclusion_policy_capacity": policies,
              "candidate_geometry_and_exposure_hmac_sha256": candidate_commitment(secret, rows, graph, matched, normalized_hits, token_hits),
              "model_executed": False, "panel_materialized": False, "private_rows_exported": False}
    return result, (rows, graph, matched, normalized_hits, token_hits)


def digest_opaque(secret, domain, value):
    return hmac.digest(secret, (domain + ":" + str(value)).encode(), "sha256").hex()


def materialize(data, secret, policy, preflight_pin, lock_pin):
    rows, graph, matched, normalized_hits, token_hits = data
    selected, capacity = components(rows, graph, matched, normalized_hits, token_hits, policy)
    members = defaultdict(list)
    for i, (row, *_) in enumerate(rows):
        members[graph.root(i)].append(row["id"])
    joined = []
    for root, i in selected.items():
        row, _, cohort, _ = rows[i]
        view_id = digest_opaque(secret, "2wiki-native-wire-case-v1", row["id"])
        family = digest_opaque(secret, "2wiki-native-owner-family-v1", packed(sorted(members[root])).hex())
        flip = int(digest_opaque(secret, "2wiki-native-mirror-start-v1", row["id"])[-1], 16) % 2
        order = (flip, 1 - flip)
        item = matched[i]
        wire_row = {"id": view_id, "presentations": [item["words"][index] for index in order]}
        owner_row = {"id": view_id, "family": family, "cohort": cohort,
                     "orders": [{"gold_option": index, "mask": {role: item["masks"][role][index] for role in SPANS}}
                                for index in order]}
        joined.append((view_id, wire_row, owner_row))
    require(len({entry[0] for entry in joined}) == len(selected), "opaque worker IDs collided")
    joined.sort(key=lambda e: e[0])
    common = {"preflight_sha256": preflight_pin, "selection_lock_sha256": lock_pin, "precision_protocol_sha256": PRECISION_PIN}
    wire = {"study": WIRE_STUDY, **common, "option_tokens": [32, 33], "rows": [entry[1] for entry in joined]}
    key = {"study": KEY_STUDY, **common, "wire_sha256": stamp(packed(wire)), "rows": [entry[2] for entry in joined]}
    return wire, key, capacity


def owner_integrity(path, mode):
    info = path.lstat()
    require(info.st_uid == os.geteuid() and (stat.S_ISDIR(info.st_mode) if mode == 0o700 else stat.S_ISREG(info.st_mode))
            and info.st_mode & 0o777 == mode, "paths must stay in owner-only custody")


def write_exclusive(path, payload):
    with NamedTemporaryFile(prefix=".pending-", dir=path.parent) as draft:
        draft.write(packed(payload))
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, path)


def commands(args):
    owner_integrity(args.out, 0o700)
    owner_integrity(args.opaque_key, 0o600)
    secret = args.opaque_key.read_bytes()
    require(len(secret) == 32, "worker ID key must be exactly 32 owner-only random bytes")
    if args.phase == "preflight":
        path = args.out / "source-preflight.safe.json"
        require(not os.path.lexists(path), "owner preflight output already exists")
        result, _ = run_preflight(args, secret)
        write_exclusive(path, result)
        return

    saved = pinned(args.preflight, args.preflight_sha256)
    raw_lock = pinned(args.selection_lock, args.selection_lock_sha256)
    lock = json.loads(raw_lock)
    require(lock == {"study": SELECTION_STUDY, "preflight_sha256": args.preflight_sha256,
                     "precision_protocol_sha256": PRECISION_PIN, "selection_sha_domain": SELECT_SALT,
                     "exclusion_policy": lock.get("exclusion_policy"), "minimum_unlinked": lock.get("minimum_unlinked")}
            and lock["exclusion_policy"] in POLICIES and type(lock["minimum_unlinked"]) is int,
            "selection lock does not authorize this source policy")
    require(not list(args.out.iterdir()), "use a new, empty owner-only panel directory")
    result, data = run_preflight(args, secret)
    require(packed(result) == saved and lock["minimum_unlinked"] == result["forecast"]["required_unlinked"],
            "exact preflight or declared precision requirement differs")
    policy = lock["exclusion_policy"]
    require(result["hypothetical_exclusion_policy_capacity"][policy]["pure_components_after_audit"]["unlinked"]
            >= lock["minimum_unlinked"], "post-exposure unlinked component capacity misses the frozen precision target")
    wire, key, capacity = materialize(data, secret, policy, args.preflight_sha256, args.selection_lock_sha256)
    require(capacity == result["hypothetical_exclusion_policy_capacity"][policy], "panel selection differs from preflight")
    worker, owner = args.out / "worker", args.out / "owner"
    worker.mkdir(mode=0o700)
    owner.mkdir(mode=0o700)
    write_exclusive(worker / "wire.private.json", wire)
    write_exclusive(owner / "orientation.private.json", key)
    release = {"study": RELEASE_STUDY, "preflight_sha256": args.preflight_sha256,
               "selection_lock_sha256": args.selection_lock_sha256, "scope": capacity,
               "wire_sha256": stamp(packed(wire)), "owner_sha256": stamp(packed(key)), "model_executed": False,
               "worker_contains_role_or_gold_labels": False}
    write_exclusive(args.out / "handoff.safe.json", release)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase in ("preflight", "seal"):
        sub = phases.add_parser(phase)
        for name in ("out", "precision-protocol", "archive-null", "render-runner", "render-receipt", "render-protocol",
                     "source-receipt", "source-driver", "source-protocol", "repo", "train", "dev", "old-receipt",
                     "old-reservations", "supplement", "renderer", "tokenizer-dir", "fit-helper", "fit-root", "fit-work", "fit-authority", "opaque-key"):
            sub.add_argument("--" + name, type=Path, required=True)
        if phase == "seal":
            for name in ("preflight", "selection-lock"):
                sub.add_argument("--" + name, type=Path, required=True)
            for name in ("preflight-sha256", "selection-lock-sha256"):
                sub.add_argument("--" + name, required=True)
    commands(parser.parse_args())


if __name__ == "__main__":
    main()
