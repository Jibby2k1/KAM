"""Open the seven lightweight E226 terminals and seal their exact digest index."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "run-parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    roster = {"-".join(map(str, row)) for row in json.loads(args.plan.read_bytes())["checkpoints"]}
    terminals = {}
    for path in sorted(args.run_parent.glob("run-*/terminal.json")):
        body = path.read_bytes()
        record = json.loads(body)
        tag = record["tag"]
        if (record["study"] != "kam-e226-gap-serving-latency-v1"
                or record["status"] != "sealed-complete" or record["source_labels_seen"] is not False
                or tag not in roster or tag in terminals):
            raise ValueError("wrong or duplicate E226 checkpoint terminal")
        terminals[tag] = {"path": str(path.resolve()), "sha256": sha256(body).hexdigest()}
    if set(terminals) != roster or len({item["sha256"] for item in terminals.values()}) != 7:
        raise ValueError("E226 needs seven complete independent model seals")
    text = json.dumps(terminals, indent=2, sort_keys=True) + "\n"
    with args.output.open("x") as file:
        file.write(text)
    print(sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
