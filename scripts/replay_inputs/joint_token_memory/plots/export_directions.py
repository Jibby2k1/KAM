"""Create the course viewer data from the frozen angular receipts."""
import argparse
import json
from pathlib import Path

from plot_angular import AGES, ORDER, summarize


def export(receipts):
    data, _ = summarize(receipts, ORDER[:2])
    out = {}
    for arm, rows in data.items():
        out[arm] = {}
        for record in rows:
            seed = str(record["seed"])
            out[arm][seed] = {}
            for kind in ("key","query"):
                out[arm][seed][kind] = []
                for step in AGES:
                    one = record["ages"][kind]["direction"][str(step)]
                    out[arm][seed][kind].append(dict(positions=[[round(x,6) for x in pair] for pair in one["positions"]],
                         dimension=round(one["dimension"],4), meanLength=round(one["resultant"],4),
                         neighborOverlap=round(one["final_plane"]["neighbor_overlap"],4),
                         distanceCorrelation=round(one["final_plane"]["distance_correlation"],4)))
    return dict(steps=AGES, arms=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("receipts", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(export(a.receipts), allow_nan=False, separators=(",",":"))+"\n")
