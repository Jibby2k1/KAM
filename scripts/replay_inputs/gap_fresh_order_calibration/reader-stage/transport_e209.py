"""Package exactly one authorized E209 inference role, without any scorer data."""
from argparse import ArgumentParser
import gzip
import io
from pathlib import Path
import tarfile

from common import digest, require
from release_e209 import add_release, design, release_args, verify_receipt
from score_e209 import authenticate_wire


def run(a):
    cfg,lock,_=design()
    receipt=a.materialized/'role-source-receipt.json'
    src=verify_receipt(receipt,a.source_pin,a.role,cfg,lock)
    release_args(a,lock,src)
    wire=a.materialized/'reader-private'/'wire.json'
    authenticate_wire(wire,src,cfg,lock)
    allowed={'role-source-receipt.json':receipt,'reader-private/wire.json':wire}
    with a.output.open('xb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as zipped:
        with tarfile.open(fileobj=zipped,mode='w',format=tarfile.USTAR_FORMAT) as t:
            for name,p in sorted(allowed.items()):
                data=p.read_bytes()
                ti=tarfile.TarInfo(name=name)
                ti.mode=0o600
                ti.size=len(data)
                t.addfile(ti,io.BytesIO(data))
    with tarfile.open(a.output) as t:
        all_files=t.getmembers()
        require(len(all_files)==2 and all(x.isfile() and x.mode==0o600 and not x.pax_headers for x in all_files)
                and set(x.name for x in all_files)==set(allowed),'role transport does not match exact privacy allowlist')
    print('E209 label-free role transport',a.role,digest(a.output))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('calibration','held'),required=True)
    p.add_argument('--materialized',type=Path,required=True)
    p.add_argument('--source-pin',required=True)
    p.add_argument('--output',type=Path,required=True)
    add_release(p)
    import os
    os.umask(0o077)
    run(p.parse_args())
