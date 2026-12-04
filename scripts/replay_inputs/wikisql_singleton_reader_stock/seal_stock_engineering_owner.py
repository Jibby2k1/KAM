"""Reopen the fixed source layout and seal only the blinded engineering role."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import stat
import sqlite3
from tempfile import TemporaryDirectory

import paired_reader_render
import run_reader_geometry as geometry
import seal_reader_role as role


PROTOCOL = "e1c34ebddfe19f92418b6aa3ec057baed3b74ddd77dacfd7a555eb90825dae98"
GEOMETRY_RESULT = "197a7d85e183c18e8aa581c4558fd2a918007ba09e275e09f3f223768fc96f78"


def selector_key(path):
    geometry.seal.canonical_file(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        geometry.seal.require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                              and info.st_uid == os.geteuid() and info.st_size == 32, "owner-selector-key-mode-and-size")
        payload = handle.read(33)
    geometry.seal.require(len(payload) == 32, "owner-selector-key-read")
    return payload


def exact_layouts(candidates, tokenizer):
    pairs = []
    for case in candidates:
        try:
            layout = paired_reader_render.qualify_pair(case.table, case.questions, case.selected_column,
                                                     case.target_rows, tokenizer, typed_programs=case.typed_programs)
        except paired_reader_render.RenderStop as failed:
            layout = failed
        pairs.append((case, layout))
    return pairs


def write_bytes(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def run(args):
    os.umask(0o077)
    geometry.seal.check_output(args.output)
    protocol = geometry.seal.signed_bytes(args.stock_protocol, PROTOCOL, 100_000)
    geometry.seal.signed_bytes(args.layout_protocol, geometry.PROTOCOL, 100_000)
    receipt = geometry.seal.signed_bytes(args.token_geometry, GEOMETRY_RESULT, 250_000)
    count = geometry.seal.signed_bytes(args.train_capacity, geometry.CAPACITY, 250_000)
    key = selector_key(args.selector_key)
    tokenizer = geometry.ExactTokenizer(args.tokenizer, args.tokenizer_config)
    cases = geometry.replay_candidates(args, count)
    layouts = exact_layouts(cases, tokenizer)
    bundle = role.seal_engineering(layouts, geometry_bytes=receipt, protocol_bytes=protocol, key=key)
    with TemporaryDirectory(prefix=".reader-role-", dir=args.output.parent) as scratch:
        target = Path(scratch) / "ready"
        target.mkdir(mode=0o700)
        geometry.seal.require(len(bundle.shards) == 3, "blind-three-shard-roster")
        for index, payload in enumerate(bundle.shards):
            write_bytes(target / f"shard-{index}.json", payload)
        write_bytes(target / "owner-key.private.json", bundle.owner_key)
        write_bytes(target / "role.safe.json", bundle.safe)
        os.rename(target, args.output)
    return sha256((args.output / "role.safe.json").read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("protocol", "layout-protocol", "stock-protocol", "member-seal", "e641-lock", "e641-receipt",
                "archive", "output", "train-capacity", "token-geometry", "tokenizer", "tokenizer-config",
                "selector-key", "old-table-bundle", "old-half-qualification", "old-first-capacity", "old-second-capacity"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    try:
        print(run(parser.parse_args()), flush=True)
    except geometry.seal.SealStop as failure:
        raise SystemExit(f"WikiSQL engineering role stopped ({failure})") from None
    except (OSError, ValueError, TypeError, KeyError, geometry.e641.SourceStop, sqlite3.Error):
        raise SystemExit("WikiSQL engineering role stopped (fixed-replay-or-custody)") from None


if __name__ == "__main__":
    main()
