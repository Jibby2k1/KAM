"""Generated BF16 shams on realistic widths, coarse grids, and hard failures."""

import torch

import bf16_dose_calibration as calibration
from fixed_route_attention import directional_sham, same_words


WIDTH, RECEIVERS = 4096, 96
SEEDS = (297633, 881443)
WIDE_GROUPS = ("dense", "sparse", "uniform-sparse", "mixed-grid-sparse", "zero-base")


def generated_endpoints(group, generator):
    width = 32 if group == "narrow-sparse" else WIDTH
    shape = (2, RECEIVERS, width)
    base = torch.randn(shape, generator=generator)
    if group == "uniform-sparse":
        base.fill_(1.)
    if group == "mixed-grid-sparse":
        base[..., :3072] = torch.where(base[..., :3072] >= 0, 1., -1.)
    if group == "zero-base":
        base.zero_()
    scales = torch.pow(2., torch.randint(-12, 12, shape[:2] + (1,), generator=generator))
    base = (base * scales).bfloat16()
    if "sparse" not in group:
        relative = torch.pow(2., torch.randint(-17, -1, shape[:2] + (1,), generator=generator))
        noise = torch.randn(shape, generator=generator)
        return base, (base.float() + relative * scales * noise).bfloat16()

    donor = base.clone()
    for row in range(RECEIVERS):
        count = (1, 2, 3, 9)[row % 4]
        coordinates = torch.randint(width, (2, count), generator=generator)
        changed = base[:, row].gather(-1, coordinates)
        step = torch.where(torch.rand((2, count), generator=generator) < .5, -torch.inf, torch.inf).bfloat16()
        for _ in range((1, 2, 4, 9, 15)[row % 5]):
            changed = torch.nextafter(changed, step)
        donor[:, row].scatter_(-1, coordinates, changed)
    return base, donor


def check_actual_words(base, donor, sham, audits):
    assert sham.shape == base.shape and sham.dtype == base.dtype
    x, y, z = base.double(), donor.double(), sham.double()
    d, e = y - x, z - x

    def norm(value):
        return value.norm(dim=-1)

    true_dose, trial_dose = norm(d), norm(e)
    nonzero = true_dose > 0
    actual_match = (nonzero & ((trial_dose - true_dose).abs() <= .01 * true_dose)
                    & ((norm(z) - norm(y)).abs() <= .01 * norm(y)))
    assert torch.equal(audits["nonzero"], nonzero)
    assert torch.equal(audits["both_norms_matched"], actual_match)
    rotated, failed = audits["rotated"], audits["failed"]
    assert bool(actual_match[rotated].all())
    assert not bool(actual_match[failed].any())
    assert same_words(base[failed], sham[failed])
    assert same_words(donor[audits["parallel"]], sham[audits["parallel"]])
    assert bool((y[rotated] != z[rotated]).any(dim=-1).all())
    assert torch.equal(audits["shared_changed_coordinates"], ((d != 0) & (e != 0)).sum(dim=-1))

    radial = x / norm(x).clamp_min(1e-100).unsqueeze(-1)
    p, q = (d * radial).sum(-1), (e * radial).sum(-1)
    tangent = d - p.unsqueeze(-1) * radial
    trial = e - q.unsqueeze(-1) * radial
    cosine = (tangent * trial).sum(-1).abs() / (norm(tangent) * norm(trial)).clamp_min(1e-100)
    relative_radial_error = (p - q).abs() / true_dose.clamp_min(1e-100)
    ratio = norm(trial) / norm(tangent).clamp_min(1e-100)
    assert bool((cosine[rotated] <= calibration.MAX_TANGENTIAL_COSINE).all())
    assert bool((relative_radial_error[rotated] <= calibration.MAX_RADIAL_ERROR_OVER_DOSE).all())
    assert bool((ratio[rotated] >= calibration.MIN_TANGENTIAL_NORM_RATIO).all())
    assert bool((ratio[rotated] <= calibration.MAX_TANGENTIAL_NORM_RATIO).all())


def check_small_and_unattainable():
    base = torch.tensor([[[0., 0.], [1., 0.], [1., 1.]]], dtype=torch.bfloat16)
    donor = torch.tensor([[[0., 0.], [2., 0.], [1.0078125, 1.]]], dtype=torch.bfloat16)
    sham, audits = calibration.calibrate_bf16_sham(base, donor, layer=8, receiver=123)
    check_actual_words(base, donor, sham, audits)
    assert audits["method"].tolist() == [[calibration.ZERO, calibration.PARALLEL, calibration.FAILED]]

    x, y = (tensor[0, 2:].double() for tensor in (base, donor))
    radial = x / x.norm(dim=-1, keepdim=True)
    displacement = y - x
    parallel = (displacement * radial).sum(dim=-1, keepdim=True) * radial
    tangent = displacement - parallel
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    dose = displacement.norm(dim=-1, keepdim=True)
    geometry = calibration.Geometry(x, y, radial, parallel, tangent / tangent_norm, tangent_norm,
                                    dose, y.norm(dim=-1, keepdim=True))
    ray = dose.expand_as(x)
    scales = torch.linspace(0., 2., 101).double().view(-1, 1)
    doses = (calibration.rounded_ray(geometry, ray, scales).double() - x).norm(dim=-1)
    assert bool((doses.diff() >= 0).all())
    low, high = calibration.bracket_dose(geometry, ray)
    assert (low.double() - x).norm() < .99 * dose
    assert (high.double() - x).norm() > 1.01 * dose


def check_exact_signed_relocation():
    x = torch.tensor([[1., -1., 2., -2., 1., -1., 2., -2.]], dtype=torch.float64)
    y = x.clone()
    y[:, 0], y[:, 3] = 1.03125, -1.96875
    d = y - x
    radial = x / x.norm(dim=-1, keepdim=True)
    parallel = (d * radial).sum(-1, keepdim=True) * radial
    tangent = d - parallel
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    geometry = calibration.Geometry(
        x, y, radial, parallel, tangent / tangent_norm, tangent_norm,
        d.norm(dim=-1, keepdim=True), y.norm(dim=-1, keepdim=True),
    )
    sham = calibration.signed_relocation(geometry, torch.tensor([0]), layer=8, receiver=123).double()
    moved = sham - x
    assert (d != 0).sum() == (moved != 0).sum() == 2
    assert not bool(((d != 0) & (moved != 0)).any())
    assert torch.equal(d.square().sum(-1), moved.square().sum(-1))
    assert torch.equal(y.square().sum(-1), sham.square().sum(-1))

def evaluate_batch(group, generator):
    base, donor = generated_endpoints(group, generator)
    salt = {"layer": 8, "receiver": 123}
    _, previous = directional_sham(base, donor, **salt)
    sham, audits = calibration.calibrate_bf16_sham(base, donor, **salt)
    check_actual_words(base, donor, sham, audits)
    matched = int(audits["both_norms_matched"].sum())
    nonzero = int(audits["nonzero"].sum())
    counts = audits["method"].flatten().bincount(minlength=len(calibration.METHODS)).tolist()
    return previous["both_norms_matched_rows"], matched, nonzero, counts


def evaluate_generated():
    total_wide = [0, 0, 0]
    for group in (*WIDE_GROUPS, "narrow-sparse"):
        checkpoints = [evaluate_batch(group, torch.Generator().manual_seed(seed)) for seed in SEEDS]
        previous, matched, nonzero = [sum(row[index] for row in checkpoints) for index in range(3)]
        counts = [sum(row[3][index] for row in checkpoints) for index in range(len(calibration.METHODS))]
        print(group, "prior", previous, "calibrated", matched, "/", nonzero,
              dict(zip(calibration.METHODS, counts, strict=True)))
        if group in WIDE_GROUPS:
            total_wide = [total_wide[0] + previous, total_wide[1] + matched, total_wide[2] + nonzero]
    previous, matched, nonzero = total_wide
    assert 100 * matched >= 99 * nonzero, "wide generated rows missed the unchanged aggregate dose threshold"
    print("wide generated aggregate", previous, "->", matched, "/", nonzero)


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_small_and_unattainable()
    check_exact_signed_relocation()
    evaluate_generated()
