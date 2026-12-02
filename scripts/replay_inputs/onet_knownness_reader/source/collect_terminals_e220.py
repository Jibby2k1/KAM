"""Authenticate the complete roster of checkpoint terminal manifests."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "run-parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--role", choices=("calibration", "held"), required=True)
    args = parser.parse_args()
    cfg = json.loads(args.plan.read_bytes())
    roster = {"-".join(map(str, row)) for row in cfg["checkpoints"]}
    terminals = {}
    for path in sorted(args.run_parent.glob("run-*/terminal.json")):
        raw = path.read_bytes()
        item = json.loads(raw)
        if item["status"] != "complete":
            raise ValueError("a checkpoint did not complete its locked role")
        checkpoint = item["checkpoint"]
        if checkpoint in terminals or checkpoint not in roster or item["role"] != args.role or item["study"] != cfg["study"]:
            raise ValueError("unexpected, duplicate or wrong study terminal")
        terminals[checkpoint] = {"path": str(path.resolve()), "sha256": sha256(raw).hexdigest()}
    if set(terminals) != roster or len({v["sha256"] for v in terminals.values()}) != 7:
        raise ValueError("the seven distinct checkpoint score seals are incomplete")
    text = json.dumps(terminals, sort_keys=True, indent=2) + "\n"
    with args.output.open("x") as output:
        output.write(text)
    print(sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
