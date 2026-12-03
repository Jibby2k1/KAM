#!/usr/bin/env python3
"""Deterministic, source-only cohort and exact full-head grading for E697."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parent
LOCK_SHA256 = "a19173675e80009bab663566e5851b6ad790b292e5a26c0f658639cb03c66343"
STUDY = "kam-e697-trained-radial-write-v1"
HEX = re.compile("[a-f0-9]{64}")
BATCH = 16
DEPTH = 128
SEQUENCE = 257
WIDTH = 237
PAYLOAD = 104
QUERY_FLAG = 234
ALIAS_FLAG = 232
FACT_FLAG = 233


class SourceFault(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise SourceFault(reason)


def digest(payload: bytes):
    return sha256(payload).hexdigest()


def canon(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def tensor_commit(value):
    array = value.detach().cpu().contiguous().numpy()
    little = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return digest(canon({"dtype": little.dtype.str, "shape": list(little.shape)}) + b"\n" + little.tobytes())


def read_lock():
    raw = (ROOT / "E697_SOURCE_LOCK.json").read_bytes()
    require(digest(raw) == LOCK_SHA256, "e697-source-lock-sha")
    lock = json.loads(raw)
    dimensions = tuple(lock[name] for name in ("depth", "sequence", "input_width", "batch"))
    require(lock["study"] == STUDY and dimensions == (DEPTH, SEQUENCE, WIDTH, BATCH)
            and lock["profile"] == "mixed" and lock["fixed_context_block_zero_based"] == 1
            and lock["fixed_head_zero_based"] == 0, "e697-source-lock-scope")
    return lock


def audited_seed_policy(lock):
    policy = lock["historical_seed_rules"]
    bounds = policy["reserved_interval_inclusive_for_documented_ancestry"]
    fitted = [seed for seed, _ in lock["frozen_fits"]]
    require(fitted == [791513, 791543, 791553], "e697-fit-roster")
    inspected = set(fitted)
    for seed in fitted:
        for depth in policy["fit_or_refit_depths"]:
            for kind in ("fit_scene_offset", "fit_physical_order_offset", "fit_example_sampling_offset"):
                inspected.add(seed + policy[kind] + depth)
        for depth in policy["published_guard_depths"]:
            for kind in ("published_guard_scene_offset", "published_guard_order_offset", "published_guard_future_marker_offset"):
                inspected.add(seed + policy[kind] + depth)
        for depth in policy["archived_holdout_depths"]:
            for kind in ("archived_holdout_scene_offset", "archived_holdout_physical_order_offset"):
                inspected.add(seed + policy[kind] + depth)
    require(inspected and all(bounds[0] <= s <= bounds[1] for s in inspected), "e697-historical-seed-reserve")
    new = [row[name] for row in lock["roles"].values() for name in ("scene_seed", "order_seed")]
    require(len(set(new)) == 6 and all(s > bounds[1] for s in new) and not inspected.intersection(new),
            "e697-source-seed-overlap")
    return len(inspected)


def source_modules(repo, lock):
    repo = Path(repo).resolve(strict=True)
    for name, expected in lock["source_files"].items():
        path = repo / name
        require(path.is_file() and digest(path.read_bytes()) == expected, "e697-public-source-sha")
    for entry in (str(repo), str(repo / "scripts")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    names = ("run_kam_bitemporal_noise", "run_kam_bitemporal_decoder", "run_kam_typed_clock_guard",
             "run_kam_temporal_clock_encoding", "kam_address_local_clock")
    loaded = {name: import_module(name) for name in names}
    for name, mod in loaded.items():
        require(Path(mod.__file__).resolve() == repo / "scripts" / (name + ".py"), "e697-import-origin")
    return loaded[names[0]], loaded[names[1]], loaded[names[2]]


def strict_oracle(scene):
    """Independent tuple order, separate from upstream numeric-key argmax."""
    query, aliases, facts, gold_a, gold_f, gold_v = scene
    label_rows = []
    for read, alias_rows, fact_rows in zip(query.tolist(), aliases.tolist(), facts.tolist(), strict=True):
        workspace, alias, effective, arrival = read
        def winner(bank, identity):
            allowed = [i for i, row in enumerate(bank)
                       if row[0] == workspace and row[1] == identity and row[3] <= effective and row[4] <= arrival]
            require(bool(allowed), "e697-empty-oracle-lane")
            best = max((bank[i][3], bank[i][4]) for i in allowed)
            tied = [i for i in allowed if (bank[i][3], bank[i][4]) == best]
            require(len(tied) == 1, "e697-oracle-tie")
            return tied[0]
        aid = winner(alias_rows, alias)
        entity = alias_rows[aid][2]
        fid = winner(fact_rows, entity)
        label_rows.append((aid, fid, entity, fact_rows[fid][2]))
    audited = torch.tensor(label_rows, dtype=torch.int64)
    require(torch.equal(audited[:, 0], gold_a) and torch.equal(audited[:, 1], gold_f)
            and torch.equal(audited[:, 3], gold_v), "e697-independent-oracle-mismatch")
    return audited


def unpermuted_fingerprints(scene):
    q, als, facts, _, chosen, _ = scene
    rows = []
    for qt, ab, fb, index in zip(q.tolist(), als.tolist(), facts.tolist(), chosen.tolist(), strict=True):
        # The pair remains the same family after moving its focal payload or shuffling physical records.
        fb[index][2] = -1
        rows.append(digest(canon([qt, sorted(ab), sorted(fb)])))
    require(len(set(rows)) == len(rows), "e697-duplicate-source-family")
    return tuple(rows)


def _validated_arrangement(guard, raw, expected_query):
    tokens, query = guard.guarded_tokens(raw, ranked=True)
    require(torch.equal(query, expected_query.to(raw.device)), "e697-native-query-index")
    require(tokens.shape == raw.shape and tokens.dtype == torch.float32 and bool(torch.isfinite(tokens).all()),
            "e697-native-carrier-shape")
    q_marker = tokens[..., QUERY_FLAG].eq(1)
    require(bool(q_marker.sum(-1).eq(1).all())
            and bool(q_marker.gather(1, query[:, None]).all()), "e697-native-query-marker")
    return tokens, query


def prepare(repo, raw, expected_query):
    """Prepare one native physical B16 call on its actual execution device."""
    require(tuple(raw.shape) == (BATCH, SEQUENCE, WIDTH) and raw.dtype == torch.float32
            and tuple(expected_query.shape) == (BATCH,) and expected_query.dtype == torch.int64,
            "e697-exact-b16-shape")
    _, _, guard = source_modules(repo, read_lock())
    return _validated_arrangement(guard, raw, expected_query)


def verify_imposed_payload(raw0, raw1, slot, first_label, second_label):
    row = torch.arange(raw0.shape[0])
    expected = torch.zeros_like(raw0, dtype=torch.bool)
    expected[row, slot, PAYLOAD + first_label] = True
    expected[row, slot, PAYLOAD + second_label] = True
    require(torch.equal(raw0.ne(raw1), expected), "e697-paired-payload-only")
    require(bool(raw0[row, slot, FACT_FLAG].eq(1).all()) and bool(raw1[row, slot, FACT_FLAG].eq(1).all()),
            "e697-focal-fact-marker")


@dataclass(frozen=True)
class Cohort:
    raw: torch.Tensor
    arranged: torch.Tensor
    query: torch.Tensor
    targets: torch.Tensor
    family_ids: tuple[str, ...]
    safe: dict
    _family_fingerprints: tuple[str, ...]

    def blind_batch(self, batch_index):
        """Return just the worker tensors, ordered as eight adjacent two-world families."""
        require(type(batch_index) is int and 0 <= batch_index < len(self.family_ids) // 8,
                "e697-batch-index")
        family = slice(batch_index * 8, batch_index * 8 + 8)
        return self.raw[family].reshape(BATCH, SEQUENCE, WIDTH), self.query[family].reshape(BATCH)


def _role_receipt(role, spec, identities, rows, raw, query, targets, snapshot, slots):
    families = spec["families"]
    sizes = query[:, 0] + 1
    return {
        "study": STUDY,
        "role": role,
        "status": "source-qualified",
        "source_lock_sha256": LOCK_SHA256,
        "families": families,
        "views": families * 2,
        "depth": DEPTH,
        "physical_sequence": SEQUENCE,
        "input_width": WIDTH,
        "batch_size": BATCH,
        "raw_carrier_sha256": tensor_commit(raw),
        "target_labels_sha256": tensor_commit(targets),
        "query_coordinates_sha256": tensor_commit(query),
        "family_roster_sha256": digest(canon(identities)),
        "unordered_numeric_family_bank_sha256": digest(canon(rows)),
        "cpu_preview_arranged_sha256": tensor_commit(snapshot),
        "query_interior_families": int((query[:, 0] < SEQUENCE - 1).sum()),
        "minimum_covisible_positions": int(sizes.min()),
        "maximum_covisible_positions": int(sizes.max()),
        "independent_strict_oracle_families": families,
        "only_winning_fact_payload_was_changed": True,
        "exact_query_and_mask_matched_between_worlds": True,
        "canonical_slot_reconciliations": len(slots),
        "model_calls": 0,
        "checkpoint_files_opened": False,
        "assessment_materialized": role == "assessment",
    }


def _materialize(repo, role, lock):
    spec = lock["roles"][role]
    n = spec["families"]
    require(SEQUENCE == 2 * DEPTH + 1 and n % 8 == 0, "e697-fixed-source-geometry")
    generator, renderer, guard = source_modules(repo, lock)
    with torch.inference_mode():
        scene = generator.generate(spec["scene_seed"], n, DEPTH, "mixed", "cpu")
        independent = strict_oracle(scene)
        winner_alt = tuple(z.clone() for z in scene)
        sample = torch.arange(n)
        expected_alt = (independent[:, 3] + 71) % 128
        winner_alt[2][sample, independent[:, 1], 2] = expected_alt
        winner_alt[5][...] = expected_alt
        alt_independent = strict_oracle(winner_alt)
        require(torch.equal(independent[:, :3], alt_independent[:, :3])
                and torch.equal(alt_independent[:, 3], expected_alt), "e697-swapped-source-oracle")
        order = renderer.record_order(n, DEPTH, spec["order_seed"], "cpu")
        raw0, entity0, value0 = renderer.encode(scene, order, hide_query_clock=True)
        raw1, entity1, value1 = renderer.encode(scene, order, swap=True, hide_query_clock=True)
        separate, sep_entity, sep_value = renderer.encode(winner_alt, order, hide_query_clock=True)
        require(torch.equal(raw1, separate) and torch.equal(entity1, sep_entity) and torch.equal(value1, sep_value),
                "e697-independent-source-swap")
        truth = torch.stack((independent[:, [2, 3]], alt_independent[:, [2, 3]]), dim=1)
        encoded = torch.stack((torch.stack((entity0, value0), -1), torch.stack((entity1, value1), -1)), dim=1)
        require(torch.equal(encoded, truth), "e697-encoder-label-parity")
        require(raw0.shape == (n, SEQUENCE, WIDTH) and raw0.dtype == torch.float32
                and bool(raw0[:, -1, QUERY_FLAG].eq(1).all()), "e697-fixed-physical-source")
        original_pos = order.eq((DEPTH + independent[:, 1])[:, None]).long().argmax(-1)
        verify_imposed_payload(raw0, raw1, original_pos, value0, value1)
        visible = raw0[..., -2:].le(0).all(-1)
        require(torch.equal(visible, raw1[..., -2:].le(0).all(-1)) and bool(visible[:, -1].all()),
                "e697-admitted-mask-pair")
        q = visible.sum(-1) - 1
        require(bool((q + 1 >= lock["minimum_covisible_positions_including_query"]).all()),
                "e697-covisible-source-floor")
        # Independent stable partition oracle for original physical-token map.
        stable = torch.tensor([sorted(range(SEQUENCE), key=lambda i: not flags[i]) for flags in visible.tolist()])
        physical_order, verified_q = guard.admit_order(raw0)
        require(torch.equal(physical_order, stable) and torch.equal(verified_q, q)
                and bool(stable.gather(1, q[:, None]).eq(SEQUENCE-1).all()), "e697-independent-stable-partition")
        guarded0, _ = _validated_arrangement(guard, raw0, q)
        guarded1, _ = _validated_arrangement(guard, raw1, q)
        guarded_pos = stable.eq(original_pos[:, None]).long().argmax(-1)
        require(bool((guarded_pos < q).all()) and bool(
            guarded0[..., [ALIAS_FLAG, FACT_FLAG, QUERY_FLAG]].sum(-1).eq(1).all()), "e697-native-role-geometry")
        verify_imposed_payload(guarded0, guarded1, guarded_pos, value0, value1)
        raw = torch.stack((raw0, raw1), dim=1).contiguous()
        arranged = torch.stack((guarded0, guarded1), dim=1).contiguous()
        query = q[:, None].repeat(1, 2).contiguous()
        identities = tuple(digest(canon([STUDY, "family", role, spec["scene_seed"], i])) for i in range(n))
        fingerprints = unpermuted_fingerprints(scene)
        receipt = _role_receipt(role, spec, identities, fingerprints, raw, query, truth, arranged, guarded_pos)
    return Cohort(raw, arranged, query, truth, identities, receipt, fingerprints)


def build(repo, role, *, commissioning_receipt=None, commissioning_sha256=None):
    """Assessment can be materialized only after exact source-local commissioning."""
    lock = read_lock()
    audited_seed_policy(lock)
    require(role in lock["roles"], "e697-unknown-source-role")
    if role != "assessment":
        require(commissioning_receipt is None and commissioning_sha256 is None, "e697-unexpected-commissioning-input")
        return _materialize(repo, role, lock)
    require(commissioning_receipt is not None and isinstance(commissioning_sha256, str)
            and HEX.fullmatch(commissioning_sha256), "e697-assessment-requires-commissioning")
    path = Path(commissioning_receipt)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 4096,
            "e697-commissioning-receipt-bounds")
    payload = path.read_bytes()
    require(len(payload) <= 4096 and digest(payload) == commissioning_sha256, "e697-commissioning-receipt-sha")
    def unique_fields(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "e697-commissioning-duplicate-field")
        return result
    try:
        verdict = json.loads(payload.decode("ascii"), object_pairs_hook=unique_fields)
    except SourceFault:
        raise
    except (UnicodeError, ValueError) as error:
        raise SourceFault("e697-commissioning-receipt-schema") from error
    require(isinstance(verdict, dict) and verdict.get("study") == STUDY
            and verdict.get("role") == "commissioning" and verdict.get("status") == "source-qualified"
            and verdict.get("source_lock_sha256") == LOCK_SHA256
            and verdict.get("assessment_materialized") is False, "e697-commissioning-receipt-schema")
    commission = _materialize(repo, "commissioning", lock)
    require(canon(verdict) == canon(commission.safe), "e697-commissioning-exact-local-replay")
    held = _materialize(repo, "assessment", lock)
    require(not set(commission._family_fingerprints).intersection(held._family_fingerprints),
            "e697-cross-role-family-collision")
    held.safe["commissioning_receipt_sha256"] = commissioning_sha256
    held.safe["exact_no_family_overlap_with_commissioning"] = True
    return held


def margins(logits, targets):
    """Compare both original native heads to every rival of that head, preserving exact ties."""
    require(logits.ndim >= 2 and logits.shape[-1] == 192 and logits.is_floating_point()
            and tuple(targets.shape) == (*logits.shape[:-1], 2) and targets.dtype == torch.int64
            and bool(torch.isfinite(logits).all()), "e697-grading-shape")
    def per_head(values, choices):
        require(bool(((choices >= 0) & (choices < values.shape[-1])).all()), "e697-target-outside-head")
        choices = choices.to(values.device).unsqueeze(-1)
        values = values.double()
        own = values.gather(-1, choices).squeeze(-1)
        other = values.scatter(-1, choices, -torch.inf).amax(-1)
        return own - other
    return per_head(logits[..., :64], targets[..., 0]), per_head(logits[..., 64:], targets[..., 1])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repository", type=Path, required=True)
    cli.add_argument("--role", choices=("fixture", "commissioning", "assessment"), required=True)
    cli.add_argument("--commissioning-receipt", type=Path)
    cli.add_argument("--commissioning-sha256")
    args = cli.parse_args()
    try:
        role = build(args.repository, args.role, commissioning_receipt=args.commissioning_receipt,
                     commissioning_sha256=args.commissioning_sha256)
    except SourceFault as error:
        cli.exit(2, str(error) + "\n")
    print(json.dumps(role.safe, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
