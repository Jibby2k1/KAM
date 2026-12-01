"""Build independent projected parsings for already verified downloads."""
from concurrent.futures import ProcessPoolExecutor
import json

from audit_main import PROJECTED, project
from fetch_indexes import LEDGER
from fetch_release import WORK


def prepare(job):
    project(*job)


def main():
    ledger = json.loads(LEDGER.read_bytes())
    signed = json.loads((WORK / "signed-budget.json").read_bytes())
    pending = {}
    for row in signed["releases"]:
        for index, pin in row["indexes"].items():
            digest = pin["sha256"]
            source = "/Sources" in index
            kind = "sources" if source else "packages"
            if digest in ledger["verified"] and not (PROJECTED / f"{digest}.{kind}.json.gz").exists():
                pending[digest] = (digest, source, pin)
    PROJECTED.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as workers:
        for _ in workers.map(prepare, pending.values()):
            pass
    print(f"Projected {len(pending)} new signed indexes with independent parser checks.")


if __name__ == "__main__":
    main()
