"""Create fresh private model device stages from the admitted SemEval portable arrays."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile

HERE=Path(__file__).resolve().parent
FAMILIES={"cause-effect","instrument-agency","component-whole","message-topic"}
ARMS={"literal","anonymized","identity_only"}

def digest(path): return sha256(path.read_bytes()).hexdigest()

def new(args):
    os.umask(0o077)
    sample=json.loads(args.reader.read_bytes())
    answers=json.loads(args.gold.read_bytes())
    assert set(sample)==set(answers)==FAMILIES
    for f,options in sample.items():
        assert set(options)==ARMS and len(answers[f])==12
        for arm,local in options.items():
            assert len(local)==12
            for pair,targets in zip(local,answers[f],strict=True):
                assert len(pair)==2 and sorted(targets)==[-1,1]
                for rows in pair:
                    assert len(rows)==4
                    assert all(set(x)=={"prompt","alignment"} for x in rows)
                    assert sorted(v["alignment"] for v in rows)==[-1,-1,1,1]
                    assert all(isinstance(v["prompt"],str) and v["prompt"] for v in rows)
        for i in range(12):
            for j in range(2):
                assert len({tuple(d["alignment"] for d in options[arm][i][j]) for arm in ARMS})==1
    lock={"protocol_sha256":digest(HERE/"protocol.json"),"code_sha256":digest(HERE/"semeval_score.py"),
          "reader_sha256":digest(args.reader),"gold_sha256":digest(args.gold),
          "source_admission_sha256":digest(args.admission),
          "backbone_loaders_sha256":{"mlx":digest(args.mlx_loader),"cuda":digest(args.cuda_loader)}}
    for root in args.output:
        root.mkdir(mode=0o700)
        copyfile(args.reader,root/"private-reader.json")
        copyfile(args.gold,root/"private-gold.json")
        with (root/"trial-lock.json").open("x") as output:
            json.dump(lock,output,indent=2,sort_keys=True)
            output.write("\n")
    print({"pairs":48,"arms":3,"views_per_arm":384,"devices":len(args.output)},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reader","gold","admission","mlx-loader","cuda-loader"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--output",nargs="+",type=Path,required=True)
    new(parser.parse_args())
