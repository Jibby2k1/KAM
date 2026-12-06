"""Render the exact paired scorecard rows from independently replayed aggregates."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def interval(entry):
    mean=entry["mean"]
    low,high=entry["doc_ci95"]
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"


def main(pilot, transfer, out):
    w=read(pilot)
    t=read(transfer)["results"]
    lines=["| Arm | WikiText-103 | U.S. Senate | Gutenberg |",
           "| --- | ---: | ---: | ---: |"]
    for m,label in (("short","Short dot"),("wide","Wide dot"),("local","Local cache"),
                    ("fixed","Fixed distant cache"),("affine","Affine gate"),("product","Product gate")):
        entries=[w["scores"][m]["all"]["loss"]["mean"],t["crec"]["scores"][m]["mean"],
                 t["book"]["scores"][m]["mean"]]
        lines.append("| "+label+" | "+" | ".join(f"{v:.4f}" for v in entries)+" |")
    lines.extend([f'| Selected byte count | {w["count_nll"]:.4f} | {t["crec"]["count"]:.4f} | {t["book"]["count"]:.4f} |',
                  "", "| Paired NLL saved | WikiText-103 | U.S. Senate | Gutenberg |",
                  "| --- | ---: | ---: | ---: |"])
    for k,label in (("fixed_over_local","Allocate 8 of 24 slots to distant evidence"),
                    ("product_over_fixed","Product over fixed distant cache"),
                    ("product_over_affine","Product over affine"),
                    ("product_over_wide","Product over wide dot"),("wide_over_short","Wide over short dot")):
        a=w["comparisons"][k]["all"]
        b=t["crec"]["comparison"][k]["all"]
        c=t["book"]["comparison"][k]["all"]
        lines.append("| "+label+" | "+" | ".join(interval(z) for z in (a,b,c))+" |")
    out.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("transfer",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.pilot,a.transfer,a.output)
