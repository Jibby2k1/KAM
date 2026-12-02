"""Reproduce the exact E185 one-thread trial against sealed local ancestors."""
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


def comparable(data,excluded):
    return {k:v for k,v in data.items() if k not in excluded}


def run(original):
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with TemporaryDirectory(prefix='e185-offline-') as temp:
        work=Path(temp)/'decoder_warm_online_e185'; rec=work/'receipts'; rec.mkdir(mode=0o700,parents=True)
        for name in ('decoder_global_readout_e183','decoder_conditioning_e181','decoder_conditioning_e179'):
            (work.parent/name).symlink_to((original.parent/name).resolve(strict=True),target_is_directory=True)
        for name in ('PROTOCOL.md','design.json','run_e185.py','verify_independent.py','verify_independent_e183.py'):
            copy2(HERE/name,work/name)
        copy2(HERE/'receipts/design-lock.json',rec)
        command=[sys.executable,'-B','run_e185.py']
        subprocess.run([*command,'prepare'],cwd=work,env=env,check=True,timeout=120,capture_output=True)
        q=load(rec/'pre-held-qualification.json'); reference=load(HERE/'receipts/pre-held-summary.json')
        omitted={'fixture_ids_private','fixture_episodes','original_private_preheld_sha256','qualification_seconds','profile_projected_seconds'}
        if (comparable(q,omitted)!=comparable(reference,omitted) or len(q['fixture_ids_private'])!=reference['fixture_episodes']):
            raise ValueError('replayed admission differs')
        subprocess.run([*command,'held'],cwd=work,env=env,check=True,timeout=120-q['qualification_seconds'],capture_output=True)
        held=load(rec/'held-outcome.json'); target=load(HERE/'receipts/held-outcome.json')
        omitted={'preheld_sha256','elapsed_seconds'}
        if comparable(held,omitted)!=comparable(target,omitted):
            raise ValueError('held outcome differs')
        subprocess.run([sys.executable,'-B','verify_independent.py'],cwd=work,env=env,check=True,timeout=120,capture_output=True)
        audit=load(rec/'independent-readback.json'); target=load(HERE/'receipts/independent-readback.json')
        omitted={'held_receipt_sha256','preheld_receipt_sha256'}
        if comparable(audit,omitted)!=comparable(target,omitted):
            raise ValueError('independent regrade differs')
    print('E185 isolated replay reproduced the locked admission, held results and independent regrade.')


def main():
    parser=ArgumentParser(description=__doc__);parser.add_argument('--archive-root',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args.archive_root.resolve(strict=True))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        raise SystemExit(f'E185 offline replay failed with {type(exc).__name__}.') from None


if __name__=='__main__':
    main()
