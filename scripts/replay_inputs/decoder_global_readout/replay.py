"""Run the frozen E183 study and independent grader in a temporary offline directory."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def trim(data,excluded):
    return {k:v for k,v in data.items() if k not in excluded}


def replay(original):
    prior=original.parent
    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with TemporaryDirectory(prefix='e183-offline-') as temp:
        work=Path(temp)/prior.name/'decoder_global_readout_e183'
        rec=work/'receipts'; rec.mkdir(mode=0o700,parents=True)
        for name in ('decoder_conditioning_e181','decoder_conditioning_e179','decoder_matched_rank_e173',
                     'decoder_prequential_e163','decoder_coordinate_e166','decoder_whitening_e169'):
            (work.parent/name).symlink_to((prior/name).resolve(strict=True),target_is_directory=True)
        for name in ('PROTOCOL.md','design.json','run_e183.py','verify_independent.py'):
            copy2(HERE/name,work/name)
        copy2(HERE/'receipts/design-lock.json',rec)
        runner=[sys.executable,'-B','run_e183.py']
        subprocess.run([*runner,'dev'],cwd=work,env=environment,check=True,timeout=120,capture_output=True)
        dev=load(rec/'fit-development-qualification.json')
        reference=load(HERE/'receipts/fit-development-summary.json')
        ignore={'projected_seconds','fit_dev_seconds','original_private_fit_dev_sha256','fit_episode_ids_private','development_episode_ids_private'}
        if trim(dev,ignore)!=trim(reference,ignore):
            raise ValueError('fit and development aggregate differs')
        subprocess.run([*runner,'held'],cwd=work,env=environment,check=True,timeout=120-dev['fit_dev_seconds'],capture_output=True)
        held=load(rec/'held-outcome.json')
        target=load(HERE/'receipts/held-outcome.json')
        ignore={'time_seconds','fit_dev_sha256'}
        if trim(held,ignore)!=trim(target,ignore):
            raise ValueError('held aggregate differs')
        subprocess.run([sys.executable,'-B','verify_independent.py'],cwd=work,env=environment,check=True,timeout=120,capture_output=True)
        current=load(rec/'independent-readback.json')
        target=load(HERE/'receipts/independent-readback.json')
        ignore={'fit_dev_sha256','held_sha256'}
        if trim(current,ignore)!=trim(target,ignore):
            raise ValueError('independent regrade differs')
    print('E183 offline exact replay reproduced the fit certificates, held metrics and independent regrade.')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root',type=Path,required=True)
    args=parser.parse_args()
    try:
        replay(args.archive_root.resolve(strict=True))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        raise SystemExit(f'E183 offline replay failed with {type(exc).__name__}.') from None


if __name__=='__main__':
    main()
