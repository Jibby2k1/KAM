"""Owner-local assembly of a pinned fit, development or held tape."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from fit_loss_grid import FIELDS, ROLES, tape_read, tape_write


def merge(source, source_pin, role, shards, out):
    source_bytes = source.read_bytes()
    if sha256(source_bytes).hexdigest() != source_pin:
        raise ValueError("role source commitment mismatch")
    expected = [r["id"] for r in json.loads(source_bytes)["rows"]]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("source role has no rows or duplicate IDs")
    ordered = sorted((tape_read(path, pin) for path, pin in shards), key=lambda s: s[0]["start"])
    if not ordered:
        raise ValueError("at least one committed tape shard is required")
    reference, measured, _ = ordered[0]
    next_start = 0
    for meta, mask, fields in ordered:
        start, stop = meta["start"], meta["stop"]
        if (start != next_start or meta["total"] != len(expected) or meta["role"] != role
                or meta["source_pin"] != source_pin):
            raise ValueError("shard ranges, source or role disagree")
        if (meta["config"] != reference["config"] or meta["selection_pin"] != reference["selection_pin"]
                or not np.array_equal(mask, measured)):
            raise ValueError("shard protocol or taped coefficient cells disagree")
        if fields["source_ids"].tolist() != expected[start:stop]:
            raise ValueError("shard IDs do not match the sealed source order")
        next_start = stop
    if next_start != len(expected):
        raise ValueError("shards must cover exactly the whole role")
    full_meta = {**reference, "start": 0, "stop": len(expected)}
    full = {name: np.concatenate([part[2][name] for part in ordered]) for name in FIELDS}
    tape_write(out, full_meta, measured, full)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--source-pin", required=True)
    cli.add_argument("--role", required=True, choices=ROLES)
    cli.add_argument("--shard", action="append", nargs=2, required=True, metavar=("TAPE", "SHA256"))
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    os.umask(0o077)
    merge(options.source, options.source_pin, options.role,
          [(Path(p), h) for p, h in options.shard], options.out)
