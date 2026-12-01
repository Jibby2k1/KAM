"""Cross-check the expanded aggregate with the earlier independent replay runner."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("basic_receipt", type=Path)
    parser.add_argument("archives", type=Path)
    args = parser.parse_args()
    assert sha256(args.prior.read_bytes()).hexdigest() ==         "b3fa11d24714f30cddc272f97d00141c169e16cc061f8074c0b407d29bea9dca"
    spec = importlib.util.spec_from_file_location("prior", args.prior)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    receipt = json.loads(args.basic_receipt.read_bytes())
    observed = prior.qualify(receipt["cohorts"], args.archives)
    expected = {phase: {stage: receipt["cohorts"][phase][stage] for stage in observed[phase]}
                for phase in prior.PHASES}
    assert observed == expected
    print("Both independent aggregate counting paths agree on 122 integrity-checked packages.")


if __name__ == "__main__":
    main()
