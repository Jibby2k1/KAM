"""Run a CPU smoke check and reproduce every GPU cell on a local CUDA installation.

Output directory must be new. Use plot_balance.py with the new directory after
this script finishes. Never overwrites the packaged measurements.
"""
from pathlib import Path
import argparse,itertools,os,shutil,subprocess,sys
from reduce_balance import LAWS,OPS,reduce,sha

HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for name in ("study.py","INPUT.sha256"):
        shutil.copyfile(HERE/name,out/name)
    assert (out/"INPUT.sha256").read_text().split()==[sha(out/"study.py"),"study.py"]
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    cmd=[sys.executable,"-B","study.py"]
    subprocess.run(cmd,cwd=out,env=env,check=True)
    for law,opt,block in itertools.product(LAWS,OPS,("0","1")):
        subprocess.run(cmd+[law,opt,block],cwd=out,env=env,check=True)
        f=out/f"{law}-{opt}-{block}.npz"
        f.with_suffix(".sha256").write_text(sha(f)+"  "+f.name+"\n")
    reduce(out,out)
