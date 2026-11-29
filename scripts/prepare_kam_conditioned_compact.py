#!/usr/bin/env python3
"""Render the frozen conditioned selector at the original 1K read budget."""
import argparse
from pathlib import Path

from benchmark_kam_conditioned_native_retrieval import PROTOCOL as PARENT, context, select
from kam_adapter_preservation import digest
from prepare_kam_compact_retrieve_read import prepare
from prepare_kam_evidence_loss import read

PROTOCOL="kam-conditioned-native-compact-read-v1"
DIRECTORY="conditioned-compact-read"
MODE="conditioned"


def prepare_conditioned(root,work,gold):
    experiment=work/"conditioned-native-retrieval.json"
    old=work/"compact-retrieve-read"/"manifest.json"
    study=read(experiment)
    assert study["protocol"]==PARENT and study["primary_gate"] and study["fixture_sha256"]==digest(old)
    chosen=study["selected"]
    alpha,beta=chosen["alpha"],chosen["beta"]

    def selector(row,shown,status,fit):
        detail=context(row | {"present":row[status]},shown,fit)
        return {MODE:sorted(select(detail,alpha,beta))}

    prepare(root,work,gold,selector=selector,modes=(MODE,),directory=DIRECTORY,protocol=PROTOCOL,
            extra={"cpu_conditioned_sha256":digest(experiment),"unconditioned_1k_sha256":digest(old),
                   "conditioned_selector":{"alpha":alpha,"beta":beta}})
    result=read(work/DIRECTORY/"manifest.json")
    assert len(result["cases"])==len(study["cases"])
    for new,reference in zip(result["cases"],study["cases"],strict=True):
        r=new["coverage"]["present"][MODE]
        assert new["id"]==reference["id"]
        assert (r["r1"],r["all"])==(reference["conditioned"]["first"],reference["conditioned"]["complete"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","gold"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare_conditioned(a.root,a.work,a.gold)
