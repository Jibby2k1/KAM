"""Replay the exact E484 transitions after the primary E471 grade seals."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np

from transition_e484 import summary

PARENT_STAGE = "79d2606561b0bcd78ca06c51107859ad9f7191afa4a0a0c879cb5c7610dfc5ee"
PROTOCOL = "495aa071236bae578b4f836d22e1c6286877fdf3639bf2d35e02e719982a371c"
ROOT = Path(__file__).resolve().parent


def verified_parent(p):
    folder = p.resolve(strict=True)
    manifest = folder / "E471_STAGE.sha256"
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != PARENT_STAGE:
        raise ValueError("e484-exact-parent-stage")
    for line in raw.decode("ascii").splitlines():
        want, name = line.split("  ", 1)
        source = folder / name
        if source != source.resolve(strict=True) or source.parent != folder or sha256(source.read_bytes()).hexdigest() != want:
            raise ValueError("e484-exact-parent-source-bytes")
    sys.path.insert(0,str(folder))
    owner = import_module("owner_e471")
    if Path(owner.__file__).resolve() != folder / "owner_e471.py":
        raise ValueError("e484-exact-parent-import")
    owner.verify_stage(PARENT_STAGE)
    return owner


def stage(expected, owner):
    manifest = ROOT / "E484_STAGE.sha256"
    seen = {}
    for line in owner.read(manifest,expected,limit=8192).decode("ascii").splitlines():
        want, name = line.split("  ",1)
        if name in seen or (ROOT / name).parent != ROOT:
            raise ValueError("e484-exact-stage-source-roster")
        owner.read(ROOT / name,want,limit=2*1024**2)
        seen[name] = want
    if set(seen) != {"PROSPECTIVE_E484.md","transition_e484.py","fixture_e484.py","GENERATED.safe.json","owner_e484.py","README.md"} \
            or seen["PROSPECTIVE_E484.md"] != PROTOCOL:
        raise ValueError("e484-exact-stage-or-protocol")


def main():
    p=ArgumentParser(description=__doc__)
    for f in ("stock", "corrected", "tokens", "materialization", "stock-selection", "fit", "calibration",
              "owner", "output", "e471-source", "e471-grade"):
        p.add_argument("--" + f, type=Path, required=True)
    for f in ("stage-sha256", "stock-sha256", "corrected-sha256", "e470-stage-sha256", "e470-protocol-sha256",
              "e472-stage-sha256", "e472-protocol-sha256", "fit-sha256", "calibration-sha256", "e471-grade-sha256"):
        p.add_argument("--" + f, required=True)
    a=p.parse_args()
    try:
        owner=verified_parent(a.e471_source)
        stage(a.stage_sha256,owner)
        grade=owner.document(a.e471_grade,a.e471_grade_sha256,private=True)
        owner.static_fields(grade,{"study":owner.STUDY,"stage_sha256":PARENT_STAGE,"role":owner.ROLE,
                                  "stock_receipt_sha256":a.stock_sha256,"corrected_receipt_sha256":a.corrected_sha256,
                                  "fit_receipt_sha256":a.fit_sha256,"calibration_receipt_sha256":a.calibration_sha256,
                                  "all_rank_files_authenticated_before_owner_keys":True},"e484-prior-frozen-primary-grade")
        original, corrected=owner.rank_documents(a)
        material, refs, offsets=owner.token_order(a,original)
        s,sr=owner.numerical_rank(a.stock,original,offsets,18)
        c,cr=owner.numerical_rank(a.corrected,corrected,offsets,20)
        owner.require(np.array_equal(s[3:8].view(np.uint64),c[:5].view(np.uint64))
                      and np.array_equal(sr[3:8],cr[:5]),"e484-stock-bitwise-parity")
        pairs=owner.owner_keys(a,material,refs,offsets)
        arms=owner.stock_arms()+owner.adjusted_arms()[5:]
        table=summary(np.concatenate((s,c[5:])),np.concatenate((sr,cr[5:])),pairs,owner.SEEDS,
                      {(m["arm"],m["seed"]):i for i,m in enumerate(arms)})
        table.update({"study":"kam-mashqa-e484-exact-center-transitions-v1","protocol_sha256":PROTOCOL,
                      "stage_sha256":a.stage_sha256,"role":owner.ROLE,"e471_grade_sha256":a.e471_grade_sha256,
                      "stock_receipt_sha256":a.stock_sha256,"corrected_receipt_sha256":a.corrected_sha256,
                      "evaluation_only_center_oracle":True,"new_model_or_held_selection":False})
        out=a.output
        owner.require(out.is_absolute() and out.parent==out.parent.resolve(strict=True),"e484-fresh-owner-path")
        raw=owner.wire(table)
        fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"wb") as stream:
            stream.write(raw)
        print(owner.digest(raw))
    except (OSError,ValueError,KeyError,OverflowError,TypeError,RuntimeError) as error:
        reason=str(error)
        raise SystemExit(reason if reason.startswith("e484-") and reason.replace("-","").isalnum()
                         else "e484-frozen-role-or-owner-grade-stop") from None


if __name__=="__main__":
    main()
