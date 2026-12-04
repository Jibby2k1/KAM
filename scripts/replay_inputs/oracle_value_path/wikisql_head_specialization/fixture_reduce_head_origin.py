"""Generated checks of concentration, fixed-fit pairing and sealed family custody."""

from argparse import Namespace
from hashlib import sha256
from math import fsum
from itertools import combinations
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_head_origin as core


def digest(name):
    return sha256(name.encode()).hexdigest()


def write(path, value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def rejects(call, message):
    try:
        call()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f"did not reject {message}")


def test_concentration():
    energy = np.zeros((4, core.HEADS))
    energy[0, [0, 1, 4, 5]] = [9, 8, 7, 6]
    energy[1] = 1
    energy[2, [8, 9, 13]] = [3, 3, 3]
    locations, selected = core.top_two(energy)
    assert locations.tolist() == [[0, 4], [0, 4], [8, 13], [0, 4]]
    assert selected.tolist() == [16, 2, 6, 0]
    share, total = core.concentration(energy)
    np.testing.assert_array_equal(share, [16 / 30, 1 / 16, 2 / 3, 0])
    np.testing.assert_array_equal(total, [30, 32, 9, 0])


def test_primary():
    shape = (core.FAMILIES, len(core.SEEDS), len(core.LAYERS))
    parent = np.full(shape, .4)
    family = np.where(np.arange(core.FAMILIES) < 24, .2, -.1)
    fit = np.array([.03, -.01, .02])
    block = np.array([.0125, -.00625, -.00625, 0])
    endpoint = parent + family[:, None, None] + fit[None, :, None] + block[None, None, :]
    score = core.paired_primary(parent, endpoint)
    np.testing.assert_allclose(list(score["mean_by_fit"].values()), .05 + fit, atol=1e-15)
    np.testing.assert_allclose(list(score["mean_by_block"].values()), .05 + fit.mean() + block, atol=1e-15)
    indices = np.random.Generator(np.random.PCG64(901232)).integers(48, size=(20_000, 48))
    expected = np.quantile(-.1 + .3 * (indices < 24).mean(axis=1) + fit.mean(), [.025, .975])
    np.testing.assert_allclose(score["paired_95_interval"], expected, atol=1e-15)
    split = np.random.Generator(np.random.PCG64(901232)).integers(48, size=(20_000, 48, 3))
    wrong = np.quantile(-.1 + .3 * (split < 24).mean(axis=(1, 2)) + fit.mean(), [.025, .975])
    assert wrong[0] > expected[0] and score["decision"] == "material_increase"
    wrong_fit = core.paired_primary(parent, parent + np.array([.1, .12, -.02])[None, :, None])
    assert wrong_fit["checks"] == {"mean_at_least_0p05": True, "lower_95_bound_positive": True,
                                    "positive_in_all_fixed_fits": False}
    small = core.paired_primary(parent, parent + .02)
    assert small["decision"] == "misses_registered_threshold" and not small["checks"]["mean_at_least_0p05"]
    unstable_parent = np.where(family[:, None, None] > 0, np.zeros(shape), .7)
    unstable_endpoint = np.where(family[:, None, None] > 0, np.full(shape, .9), 0.)
    unstable = core.paired_primary(unstable_parent, unstable_endpoint)
    assert unstable["checks"] == {"mean_at_least_0p05": True, "lower_95_bound_positive": False,
                                   "positive_in_all_fixed_fits": True}


def generated_role(role, seed):
    energy = np.ones((core.FAMILIES, len(core.LAYERS), core.HEADS))
    energy[0, 0] = 0
    if role != "parent":
        energy[..., [2, 6]] = 6. if role == "untouched" else 7. + core.SEEDS.index(seed)
        energy[0, 0] = 0
    mass = np.full_like(energy, .25)
    records = [{"id": f"generated-anonymous-family-{i:02}", "projected_energy": e.tolist(), "source_mass": m.tolist()}
               for i, (e, m) in enumerate(zip(energy, mass, strict=True))]
    allowed = [(a, b) for a, b in combinations(range(core.HEADS), 2) if a // 4 != b // 4]
    shares = []
    for block in energy.transpose(1, 0, 2):
        shares.append(fsum(max(row[a] + row[b] for a, b in allowed) / fsum(row) if fsum(row) else 0 for row in block)
                      / core.FAMILIES)
    summary = {"aggregate_projected_energy": energy.mean(axis=0).tolist(),
               "aggregate_source_mass": mass.mean(axis=0).tolist(), core.CONCENTRATION_FIELD: shares,
               core.POSITIVE_FIELD: [47, 48, 48, 48], core.ZERO_FIELD: [1, 0, 0, 0]}
    return records, summary


def generated_custody(root):
    geometry, out = root / "published-baseline", root / "owner-reduction"
    geometry.mkdir(mode=0o700)
    out.mkdir(mode=0o700)
    source = {key: digest(key) for key in ("geometry_manifest_sha256", "development_receipt_sha256", "held_half_receipt_sha256",
                                           "wire_sha256", "roster_sha256", "model_manifest_sha256")}
    pins = {str(seed): {f"{role}_{part}": digest(f"{seed}-{role}-{part}")
                        for role in core.FITS for part in ("file", "parameters")} for seed in core.SEEDS}
    pin_file = root / "invented-checkpoints.safe.json"
    checkpoint_pin = write(pin_file, {"study": "kam-wikisql-cross-fit-ov-geometry-v1", "design": {"seed_order": list(core.SEEDS)},
                                      "provenance": {"seed_checkpoint_pins": pins}})
    protocol = root / "invented-protocol.md"
    protocol_pin = write(protocol, "Generated test protocol")
    old = {"study": "kam-wikisql-development-head-mask-selection-v1", "scope": "stock development geometry only",
           **{name: source[name] for name in ("geometry_manifest_sha256", "development_receipt_sha256", "held_half_receipt_sha256")},
           "protocol_sha256": digest("old protocol"), "selection": {"geometry_only": True, "fixed_fit_ids": list(core.SEEDS),
               "blocks_one_based": list(core.LAYERS), "all_own_and_ordered_transfer_matches_passed": False}, "fit_receipts": {}}
    for index, seed in enumerate(core.SEEDS):
        part = pins[str(seed)]
        endpoint_summary = generated_role("endpoint", seed)[1]
        archived = {"study": "kam-wikisql-development-block9-12-head-geometry-v1", "phase": "stock_only",
                    "seed": seed, "array_index": index, "paired_components": core.FAMILIES, "layers": list(core.LAYERS),
                    "job_id": str(24101 + index), "adapter_sha256": part["endpoint_file"],
                    "source_checkpoint_sha256": part["parent_file"], "stock_profiles_exported": True,
                    "stock_logits_exact": True, "stock_margins_exact": True, "archived_stock_margins_exact": True,
                    "stock_output_unchanged": True, "held_worlds_accessed": False, "outcomes_exported": False,
                    **{name: old[name] for name in ("geometry_manifest_sha256", "development_receipt_sha256", "held_half_receipt_sha256",
                                                  "protocol_sha256")}, "wire_sha256": source["wire_sha256"],
                    "profiles": {name: endpoint_summary[f"aggregate_{name}"] if name in core.FIELDS else []
                                 for name in core.ARCHIVE_FIELDS}}
        archived_pin = write(geometry / f"head-geometry-{seed}.safe.json", archived)
        old["fit_receipts"][str(seed)] = {"sha256": archived_pin, "job_id": archived["job_id"], "adapter_sha256": part["endpoint_file"]}
    selection_pin = write(geometry / "head-geometry-pooled.safe.json", old)
    source |= {"origin_protocol_sha256": protocol_pin, "head_selection_sha256": selection_pin, "tokenizer_sha256": core.TOKENIZER_PIN}

    def payload(phase, seed, job, roles):
        canary, fit = phase == "canary", phase == "fit"
        identity = source | {"study": core.WORKER_STUDY, "phase": phase, "seed": seed, "job_id": job,
                             "array_index": core.SEEDS.index(seed) if fit else None, "paired_components": 2 if canary else core.FAMILIES,
                             "layers": list(core.LAYERS), "query_heads": core.HEADS, "kv_heads": core.KV_HEADS,
                             "head_dimension": 128, "worlds_per_case": 3, "mirrors_per_world": 2,
                             "checkpoint_identities": {role: {"checkpoint_sha256": pins[str(seed)][f"{role}_file"] if role != "untouched" else None,
                                                              "parameter_sha256": pins[str(seed)][f"{role}_parameters"] if role != "untouched" else None}
                                                       for role in roles}}
        safe = identity | {"stock_logits_exact": True, "stock_margins_exact": True, "archive_endpoint_margins_exact": canary or fit,
                           "archive_endpoint_aggregate_exact": fit, "archived_aggregate_fields": list(core.ARCHIVE_FIELDS) if fit else [],
                           "held_worlds_accessed": False, "outcomes_exported": False}
        if fit or canary:
            safe["endpoint_geometry_sha256"] = old["fit_receipts"][str(seed)]["sha256"]
        return identity, safe

    canary_job = "24200"
    canary_path = root / "head-origin-canary.safe.json"
    _, canary = payload("canary", core.SEEDS[0], canary_job, core.ROLES)
    canary_pin = write(canary_path, canary | {"canary_widths": [534, 705]})
    args = Namespace(protocol=protocol, checkpoint_authority=pin_file, head_geometry=geometry,
                     canary=[str(canary_path), canary_pin, canary_job], fit=[], out=out / "head-origin.safe.json")
    for index, seed in enumerate((None, *core.SEEDS)):
        folder = root / ("head-origin-base" if seed is None else f"head-origin-fit-{seed}")
        folder.mkdir(mode=0o700)
        job, roles = str(24201 + index), ("untouched",) if seed is None else core.FITS
        identity, safe = payload("base" if seed is None else "fit", seed, job, roles)
        rows, summaries = {}, {}
        for role in roles:
            rows[role], summaries[role] = generated_role(role, seed)
        family_pin = write(folder / "families.private.json", identity | {"records": rows})
        release = safe | {"family_tape_sha256": family_pin, "canary_receipt_sha256": canary_pin, "profiles_summary": summaries}
        safe_pin = write(folder / "receipt.safe.json", release)
        record = [str(folder), safe_pin, job]
        if seed is None:
            args.untouched = record
        else:
            args.fit.append([str(seed), *record])
    return args, protocol_pin, selection_pin, checkpoint_pin


def test_custody(root):
    args, protocol, selection, checkpoint = generated_custody(root)
    args.fit.reverse()
    with patch.multiple(core, PROTOCOL_PIN=protocol, HEAD_SELECTION_PIN=selection, CHECKPOINT_AUTHORITY_PIN=checkpoint):
        core.write(args)
        raw = args.out.read_bytes()
        result = json.loads(raw)
        assert result["primary_endpoint_minus_parent"]["decision"] == "material_increase"
        assert result["untouched_full_panel_evaluations"] == 1 and result["states"]["untouched"]["family_fit_blocks"] == 192
        assert result["states"]["endpoint"]["pooled"]["family_fit_blocks"] == 576
        assert result["states"]["endpoint"]["pooled"]["zero_total_family_fit_blocks"] == 3
        assert all(row["endpoint_vs_untouched"]["total"] == 8 for row in result["location_comparisons_by_fit"].values())
        assert b"generated-anonymous-family" not in raw and b'"aggregate_projected_energy"' not in raw
        assert stat.S_IMODE(args.out.stat().st_mode) == 0o600
        rejects(lambda: core.write(args), "fresh")
        args.out.unlink()

        submitted = args.fit[0]
        receipt_path = Path(submitted[1]) / "receipt.safe.json"
        tape_path = receipt_path.with_name("families.private.json")
        original_safe, original_tape = receipt_path.read_bytes(), tape_path.read_bytes()
        safe = json.loads(original_safe)
        safe["model_manifest_sha256"] = digest("a different backbone")
        submitted[2] = write(receipt_path, safe)
        reader = core.read_pinned
        def no_worker_tape(path, pin, *, private=False):
            assert not private, "opened a family tape before every safe worker passed"
            return reader(path, pin)
        with patch.object(core, "read_pinned", side_effect=no_worker_tape):
            rejects(lambda: core.write(args), "differs from the common canary")
        assert not args.out.exists()

        safe = json.loads(original_safe)
        altered = json.loads(original_tape)
        for rows in altered["records"].values():
            rows[0], rows[1] = rows[1], rows[0]
        safe["family_tape_sha256"] = write(tape_path, altered)
        submitted[2] = write(receipt_path, safe)
        rejects(lambda: core.write(args), "order differs between fit or base workers")
        assert not args.out.exists()


def main():
    test_concentration()
    test_primary()
    with TemporaryDirectory(prefix="generated-wikisql-head-origin-") as directory:
        test_custody(Path(directory))
    print("Generated head-origin distinct-group geometry, paired family bootstrap, and custody checks passed")


if __name__ == "__main__":
    main()
