"""Synthetic end-to-end fit, sealed sparse held tape, and merge validation."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from audit_fit_source_binding import audit, score_profile
from fit_loss_grid import ARMS, GRID, ROLES, STOCK, TAPE_SCHEMA, fingerprint, selected_mask, tape_write
from merge_fit_tapes import merge

CONFIG = dict(model="generated", revision="fixture", layer=16, cap=.5)
HERE = Path(__file__).resolve().parent


def source(root, role):
    path = root / (role + ".json")
    ids = [f"{role}-{i}" for i in range(6)]
    path.write_text(json.dumps({"rows": [{"id": item} for item in ids]}))
    return path, fingerprint(path), ids


def part(path, task, role, start, stop, lock=None, selection_pin=None):
    _, source_pin, ids = task
    n, arms, grid = stop-start, len(ARMS), len(GRID)
    mask = selected_mask(lock)
    loss = np.full((n, arms, grid), 3.)
    loss[:, 0, 2] -= .02
    loss[:, 1, 4] -= .09
    loss[:, 2, 5] -= .04
    loss[:, ~mask] = np.nan
    kl = np.zeros_like(loss)
    kl[:, :, GRID != 0] = .03
    kl[:, ~mask] = np.nan
    correction = loss[:, :, STOCK, None] - loss + kl
    changed = (correction != 0.).astype(float)
    changed[:, ~mask] = np.nan
    meta = dict(schema=TAPE_SCHEMA, role=role, source_pin=source_pin, config=CONFIG,
                start=start, stop=stop, total=len(ids), selection_pin=selection_pin)
    fields = dict(loss=loss, correction=correction, prediction_kl=kl, changed=changed,
                  source_ids=np.asarray(ids[start:stop]), positions=np.full(n, 6),
                  score_rms=np.repeat(np.abs(GRID)[None, :], n, axis=0),
                  score_abs_max=np.repeat((1.5*np.abs(GRID))[None, :], n, axis=0),
                  ref_error=np.zeros((n, 3)))
    tape_write(path, meta, mask, fields)
    return path, fingerprint(path)


with TemporaryDirectory(prefix="kam-fit-workflow-fixture-") as temporary:
    r = Path(temporary)
    inputs = {role: source(r, role) for role in ROLES}
    paths = {role: r / (role + ".npz") for role in ROLES}
    for role in ROLES[:2]:
        first = part(r/(role+"-a.npz"), inputs[role], role, 0, 3)
        last = part(r/(role+"-b.npz"), inputs[role], role, 3, 6)
        try:
            merge(*inputs[role][:2], role, [first, first], r/"bad.npz")
        except ValueError as error:
            assert "ranges" in str(error)
        else:
            raise AssertionError("overlapping slices were accepted")
        merge(*inputs[role][:2], role, [last, first], paths[role])
    lock_file = r/"sealed.json"
    common = ["--fit", str(paths["fit"]), "--development", str(paths["development"]),
              "--pin", fingerprint(paths["fit"]), fingerprint(paths["development"]),
              "--held-source-pin", inputs["held"][1]]
    subprocess.run([sys.executable, "-B", str(HERE/"fit_loss_grid.py"), "fit",
                    *common, "--out", str(lock_file)], check=True)
    lock = json.loads(lock_file.read_text())
    assert lock["choices"] == [[2, 4, 5]] * 3
    assert selected_mask(lock).sum() == 6
    held_part = part(r/"held-only.npz", inputs["held"], "held", 0, 6, lock, fingerprint(lock_file))
    merge(*inputs["held"][:2], "held", [held_part], paths["held"])
    output = r/"safe.json"
    command = [sys.executable, "-B", str(HERE/"fit_loss_grid.py"), "assess", *common,
               "--held", str(paths["held"]), "--held-pin", fingerprint(paths["held"]),
               "--selection", str(lock_file)]
    subprocess.run([*command, "--selection-pin", fingerprint(lock_file), "--out", str(output)], check=True)
    measured = json.loads(output.read_text())
    assert measured["passes_both"]
    qualification = r / "qualification.safe.json"
    qualification.write_text(json.dumps({
        "qualified": True, "cross_role_support_vs_any": True, "fit_qualified": 6,
        "fit_private_sha256": inputs["fit"][1],
        "retained_roles": {role: {"n": 6, "private_sha256": inputs[role][1]} for role in ROLES[1:]},
    }))
    source_paths = [inputs[role][0] for role in ROLES]
    tape_paths = [paths[role] for role in ROLES]
    audited = audit(qualification, source_paths, tape_paths, lock_file)
    assert audited["selection_replayed"] and audited["roles"]["held"]["measured_cells"] == 6
    profile = score_profile(np.array([[.1, .1, .0625, 0., .0625, .1, .1],
                                      [.25, .125, .0625, 0., .0625, .125, .25]]))
    assert profile["questions_with_equal_adjacent_levels"] == [0, 1]
    source_paths[1] = source_paths[0]
    try:
        audit(qualification, source_paths, tape_paths, lock_file)
    except ValueError as error:
        assert "development source binding mismatch" in str(error)
    else:
        raise AssertionError("the audit accepted the wrong development source")
    np.testing.assert_allclose(measured["target_correction"], [.05, .12, .07], atol=1e-12)
    np.testing.assert_allclose(measured["prediction_kl"], [.03] * 3, atol=1e-12)
    np.testing.assert_allclose(measured["key_energy_comparisons"]["affine"]["paired_interval"],
                               [.07, .07], atol=1e-12)
    result = subprocess.run([*command, "--selection-pin", "0"*64, "--out", str(r/"reject.json")],
                            check=False, capture_output=True, text=True)
    assert result.returncode != 0 and "commitment mismatch" in result.stderr
    assert not (r/"reject.json").exists()
    print("Verified paired selection, sealed sparse held tape, exact correction/cost and shard fences.")
