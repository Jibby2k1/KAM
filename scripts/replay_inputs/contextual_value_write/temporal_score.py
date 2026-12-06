"""Apply the original sealed writes without any temporal fit or selection."""
import argparse
from pathlib import Path

import numpy as np
import torch

from prepare import sha_file
from readout import SEEDS, read, write
from state_fit import load
from state_score import score, signatures


def run(study, temporal):
    seal=study/"SEALED.json"
    lock=read(seal)
    assert lock==signatures(study)
    exemplar=read(study/"features"/"train.json")
    fresh=read(temporal/"features"/"fresh.json")
    for key in ("basis","checkpoint"):
        assert fresh[key]==exemplar[key]
    assert sha_file(temporal/"fresh_tape"/"receipt.json")==fresh["tape"]
    dec=torch.as_tensor(np.load(study/"features"/"decoder.npy",allow_pickle=False),device="cuda")
    fits={s:read(study/"fits"/f"{s}.json") for s in SEEDS}
    result=score(load(temporal,"fresh","cuda"),dec,fits)
    write(temporal/"result.json",dict(panel=result,main_seal=sha_file(seal),
          temporal=sha_file(temporal/"features"/"fresh.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("temporal",type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.study,a.temporal)
