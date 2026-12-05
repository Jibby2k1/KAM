"""Export one registered fit's scalar head weights and measured component counts."""
from argparse import ArgumentParser
from pathlib import Path

from prepare import packed, signed


FIT = "3abda0b9ace2b867b5ba3522df6e548e839d8158ce3a1746da5496c8dbe5a4c9"
HELD = "d8e02c60a5bdcf348261a70be624b50640a7eb97f2a86767ace42b415f047b44"
SEED = "733301"


def export(args):
    fit,held=signed(args.fit,FIT),signed(args.held,HELD)
    if fit["study"]!="kam-english-route-composition-v1" or held["fit_sha"]!=FIT:
        raise ValueError("Exact fit and held sources are required")
    reader=fit["records"][SEED]["arms"]
    measures=held["results"]["hotpot-unseen-train"]["fits"][SEED]["arms"]
    records={}
    for head in fit["heads"]:
        records[head]=[{"weights":reader[head][str(age)]["weights"],
                        "connectivity":measures[head][str(age)]["geometry"]["components"],
                        "strict":measures[head][str(age)]["full"]["strict"][0]}
                       for age in fit["ages"]]
    args.output.write_bytes(packed({"study":fit["study"],"seed":int(SEED),"ages":fit["ages"],"records":records}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("fit","held","output"):
        parser.add_argument(name,type=Path)
    export(parser.parse_args())
