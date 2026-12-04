"""Source-independent checks for the late shape novelty analysis."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import math

import torch

import live_operator_shape as shape


def close(value, expected, tolerance=1e-11):
    assert math.isclose(value, expected, abs_tol=tolerance, rel_tol=tolerance), (value, expected)


def rejects(callback, match):
    try:
        callback()
    except shape.ShapeStop as failure:
        assert match in str(failure), str(failure)
    else:
        raise AssertionError("accepted an invalid geometric or archive state")


def factors_of(matrix):
    return matrix, torch.eye(matrix.shape[-1], dtype=torch.float64)


def dense_reference(factors):
    matrices = torch.stack([(left @ right).flatten() for left, right in factors])
    normalized = matrices / torch.linalg.vector_norm(matrices, dim=-1, keepdim=True)
    span = torch.linalg.svd(normalized[:2].T, full_matrices=False).U
    update = normalized[-1] - normalized[-2]
    projected = span @ (span.T @ update)
    return shape.diag_norm(update - projected), shape.diag_norm(update), shape.diag_norm(projected)


def test_dense_and_gauges():
    generator = torch.Generator().manual_seed(170341)
    dtype = torch.float64
    random = lambda *dims: torch.randn(dims, dtype=dtype, generator=generator)
    original = tuple((random(7, 3), random(3, 8)) for _ in shape.AGES)
    measured = shape.shape_geometry(original)
    for key, expected in zip(("late_novel_shape", "late_normalized_chord", "late_early_span_component"),
                             dense_reference(original), strict=True):
        close(measured[key], expected)

    internal = tuple(torch.linalg.qr(random(3, 3)).Q for _ in shape.AGES)
    output = torch.linalg.qr(random(7, 7)).Q
    incoming = torch.linalg.qr(random(8, 8)).Q
    reexpressed = tuple((output @ left @ rot, rot.T @ right @ incoming)
                        for (left, right), rot in zip(original, internal, strict=True))
    rescaled = tuple((left * scale, right) for (left, right), scale in
                     zip(reexpressed, (.05, 100., 1.5, 7.25), strict=True))
    transformed = shape.shape_geometry(rescaled)
    for key in ("late_novel_shape", "late_normalized_chord", "late_early_span_component",
                "early_cosine", "early_sine", "late_novel_energy_fraction"):
        close(transformed[key], measured[key])
    assert transformed["value_map_norms"] != measured["value_map_norms"]


def test_repeated_angles_and_scaling():
    e0, e1, e2 = torch.eye(4, dtype=torch.float64)[:3].reshape(3, 2, 2)
    in_span = shape.shape_geometry(tuple(map(factors_of, (e0, e1, e0, e1))))
    elsewhere = shape.shape_geometry(tuple(map(factors_of, (e0, e1, e0, e2))))
    # Each successive pair in both fixtures has a 90-degree angle.
    close(in_span["late_normalized_chord"], math.sqrt(2))
    close(elsewhere["late_normalized_chord"], math.sqrt(2))
    close(in_span["late_novel_shape"], 0.)
    close(elsewhere["late_novel_shape"], 1.)
    close(elsewhere["late_novel_energy_fraction"], .5)

    scaling = shape.shape_geometry(tuple(map(factors_of, (e0, e1, .25 * e2, 4. * e2))))
    close(scaling["late_normalized_chord"], 0.)
    close(scaling["late_novel_shape"], 0.)
    assert scaling["late_novel_energy_fraction"] is None

    rejects(lambda: shape.shape_geometry(tuple(map(factors_of, (e0, 3. * e0, e0, e2)))), "two-dimensional")
    rejects(lambda: shape.shape_geometry(tuple(map(factors_of, (e0, e0 + 1e-4 * e1, e0, e2)))), "two-dimensional")
    resolved_close = shape.shape_geometry(tuple(map(factors_of, (e0, e0 + 1.1e-3 * e1, e0, e2))))
    close(resolved_close["late_novel_shape"], 1.)
    rejects(lambda: shape.shape_geometry(tuple(map(factors_of, (e0, e1, e0 * 1e-12, e2)))), "unresolved")


def test_checkpoint_and_decision():
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "adapter-example.pt"
        identity = {"arm": "invented", "seed": 7, "layers": [7, 15, 23, 31]}
        checkpoint_identity = dict(identity, layers=tuple(identity["layers"]))
        assert checkpoint_identity != identity
        tensor = torch.eye(2, dtype=torch.float32)
        record = {"adapter": {"0.down.weight": tensor}, "identity": checkpoint_identity, "step": 64}
        torch.save(record, path)
        raw = path.read_bytes()
        pin = shape.digest(raw)

        def load(checkpoint_pin=pin, age=64):
            return shape.load_state(path, checkpoint_pin, age, identity, shapes={"down": (2, 2)}, layers=(7,))

        assert torch.equal(load()["0.down.weight"], tensor)
        rejects(lambda: load(age=128), "envelope or age")
        path.write_bytes(raw + b"unregistered")
        rejects(load, "registered bytes")
        for altered in (dict(checkpoint_identity, layers=(7, 15, 31, 23)),
                        dict(checkpoint_identity, arm="different"),
                        dict(checkpoint_identity, seed=True)):
            torch.save(dict(record, identity=altered), path)
            rejects(lambda: load(shape.digest(path.read_bytes())), "immutable fit identity")
        torch.save(dict(record, extra=True), path)
        rejects(lambda: load(shape.digest(path.read_bytes())), "envelope or age")
        record["adapter"]["0.down.weight"] = tensor.double()
        torch.save(record, path)
        rejects(lambda: load(shape.digest(path.read_bytes())), "operand")

    def fits(differences):
        return [{"seed": seed, "arms": {
            arm: {"sites": [{"layer": site, "late_novel_shape": amount if arm.endswith("silu") else 0.}
                            for site in shape.LAYERS]}
            for arm in shape.ARMS}} for seed, amount in zip(shape.SEEDS, differences, strict=True)]

    assert shape.paired_summary(fits((.05, .05, .05)))["selective_late_shape_departure_supported"]
    assert not shape.paired_summary(fits((.0499, .0499, .0499)))["selective_late_shape_departure_supported"]
    stopped = shape.paired_summary(fits((.20, .20, 0.)))
    assert stopped["mean_silu_minus_linear"] > .05 and not stopped["selective_late_shape_departure_supported"]
    modified = deepcopy(fits((.1, .1, .1)))
    modified[0]["arms"]["top4-silu"]["sites"].reverse()
    rejects(lambda: shape.paired_summary(modified), "reordered layer")


def test_native_sizes():
    generator = torch.Generator().manual_seed(4433)
    factors = tuple((torch.randn((4096, 64), generator=generator, dtype=torch.float64),
                     torch.randn((64, 4096), generator=generator, dtype=torch.float64)) for _ in shape.AGES)
    cores, gram = shape.shared_cores(factors)
    assert all(core.shape == (256, 256) for core in cores) and gram.shape == (4, 4)
    record = shape.shape_geometry(factors)
    assert 0. < record["late_novel_shape"] <= record["late_normalized_chord"]


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_dense_and_gauges()
    test_repeated_angles_and_scaling()
    test_checkpoint_and_decision()
    test_native_sizes()
    print("Invented dense reference, gauges, scaling, repeated-angle counterexample, checkpoint and 4096-wide thin trace passed.")
