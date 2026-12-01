"""Arithmetic check of locked intervention geometry, outside all p=31 splits."""
from pathlib import Path

import torch

from fit_study import ROOT, PLAN_PIN, file_hash, write_json
from intervene import (CONTROL_COUNT, PERMUTATION_OFFSET, RANDOM_BASIS_OFFSET, RESAMPLE_DRAWS,
                       RESAMPLE_SEED, fourier_basis, match_displacement, phase_controls, removal)


def main():
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(120023)
    residue=torch.arange(13).repeat(8)
    h=torch.zeros((len(residue),32),dtype=torch.float64)
    for position in range(3):
        angle=residue.double()*(torch.pi*2/13)*(position+1)
        h[:,2*position]=(4-position)*angle.cos()
        h[:,2*position+1]=(4-position)*angle.sin()
    expected=[1,2,3]
    basis,modes=fourier_basis(h,residue,13)
    assert modes==expected
    d=removal(h-h.mean(0),basis)
    torch.testing.assert_close(h+d,torch.zeros_like(h),atol=5e-14,rtol=0)
    random,_=torch.linalg.qr(torch.randn((32,6),generator=generator,dtype=torch.float64),mode='reduced')
    norm=d.norm(dim=1)
    alternative, fallback, error=match_displacement(removal(h-h.mean(0),random),random,norm)
    assert not fallback and error<1e-12
    forced, used, _=match_displacement(torch.zeros_like(alternative),random,norm)
    assert used==len(residue) and torch.allclose(forced.norm(dim=1),norm,atol=1e-13,rtol=0)
    p=phase_controls(771231,13)
    assert torch.equal(p.sort(dim=1).values,torch.arange(13).repeat(CONTROL_COUNT,1))
    with_lock={'protocol_sha256':PLAN_PIN,'fourier_calibration_runner_sha256':file_hash(ROOT/'intervene.py'),
               'fixture_code_sha256':file_hash(Path(__file__)),'independent_toy_prime':13,
               'exact_three_frequency_recovery':True,'equal_displacement_and_zero_projection_fallback_verified':True,
               'controls':CONTROL_COUNT,'phase_permutation_seed_offset':PERMUTATION_OFFSET,
               'random_basis_seed_offset':RANDOM_BASIS_OFFSET,'bootstrap_seed':RESAMPLE_SEED,
               'bootstrap_replicates':RESAMPLE_DRAWS,'fitted_study_checkpoints_or_development_metrics_opened':0}
    write_json(ROOT/'intervention-code-pre-gate-lock.json',with_lock)
    print('Independent p=13 synthetic Fourier alignment and equal-displacement geometry fixtures passed.')


if __name__=='__main__':
    main()
