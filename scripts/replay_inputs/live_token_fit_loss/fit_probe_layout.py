"""Rebuild a fixed pair of exposure probes from authenticated training inputs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
import gzip
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
STUDY = "kam-live-token-fit-loss-authority-v1"
PROTOCOL_SHA256 = "6492591efb5d85e4351d65ff7b6d24f6fe0ed7aae6731ec055c431c0e161b8ea"
ARCHIVE_SHA256 = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
AUTHORITY_SHA256 = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
TRAINING_SHA256 = "adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b"
TOKEN_MANIFEST_SHA256 = "e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "uf-hpg-2024-04-19"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
DOMAINS = ("wiki", "code", "math")
BATCHES = (4, 2, 2)
WIDTH = 512
ROLE_BATCHES = 16
ROLES = ("choose", "verify")


@dataclass(frozen=True)
class Probe:
    roles: dict
    pins: dict
    fits: dict


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def read_pinned(path, commitment):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == commitment, f"{path.name} differs from its registered SHA-256")
    return payload


def train_fit(record, seed, arm):
    identity = record["identity"]
    require((identity["seed"], identity["arm"], identity["model"], identity["revision"],
             identity["protocol_sha256"], identity["tokens_per_step"], identity["layers"], identity["parameters"])
            == (seed, arm, MODEL, REVISION, TRAINING_SHA256, 4096, [7, 15, 23, 31], 2170880),
            "original model or fit identity differs")
    history = record["history"]
    require(tuple(row["step"] for row in history) == AGES, "original checkpoint ages differ")
    return {"identity": identity, "checkpoints": {row["step"]: row["adapter_sha256"] for row in history}}


def build_authority(archive_path):
    """Extract only the authoritative training receipts for transport to the GPU stage."""
    train_archive = json.loads(gzip.decompress(read_pinned(archive_path, ARCHIVE_SHA256)))
    by_seed = {}
    for seed in SEEDS:
        by_arm = {}
        for arm in ARMS:
            record = train_archive[f"train-{seed}-{arm}"]
            fit = train_fit(record, seed, arm)
            by_arm[arm] = {"training_receipt_sha256": sha256(canonical(record)).hexdigest(),
                           "exposure_sha256": fit["identity"]["exposure_sha256"],
                           "checkpoints": fit["checkpoints"]}
        by_seed[str(seed)] = by_arm
    return {"study": STUDY, "archive_sha256": ARCHIVE_SHA256, "training_sha256": TRAINING_SHA256,
            "token_manifest_sha256": TOKEN_MANIFEST_SHA256, "fits": by_seed}


def layout(streams, seed):
    # Keep the exact historical RNG calls and native little-endian int64 layout.
    generator = torch.Generator().manual_seed(seed + 1)
    return tuple(torch.randint(0, len(stream) - WIDTH, (AGES[-1], count), generator=generator).numpy()
                 for stream, count in zip(streams, BATCHES, strict=True))


def schedule_digest(plan):
    return sha256(b"".join(array.astype("<i8", copy=False).tobytes() for array in plan)).hexdigest()


def select_windows(streams, plan, seed, *, role_batches=ROLE_BATCHES):
    def precedence(index):
        return sha256(f"kam-fit-probe-v1:{seed}:{index}".encode()).digest(), index

    retained, occupied, seen = [], [[], [], []], set()
    for index in sorted(range(AGES[0]), key=precedence):
        intervals = [sorted((int(start), int(start) + WIDTH + 1) for start in positions[index]) for positions in plan]
        if any(any(left[1] > right[0] for left, right in zip(candidate, candidate[1:]))
               or any(low < old_high and old_low < high for low, high in candidate for old_low, old_high in used)
               for candidate, used in zip(intervals, occupied, strict=True)):
            continue
        windows = [np.asarray(stream[start:start + WIDTH + 1], dtype="<u4")
                   for stream, starts in zip(streams, plan, strict=True) for start in starts[index]]
        require(all(len(window) == WIDTH + 1 for window in windows), "training exposure points outside the token stream")
        stamps = {sha256(window.tobytes()).digest() for window in windows}
        if len(stamps) != sum(BATCHES) or seen & stamps:
            continue
        for used, candidate in zip(occupied, intervals, strict=True):
            used.extend(candidate)
        seen.update(stamps)
        retained.append(np.stack(windows).astype(np.int64))
        if len(retained) == len(ROLES) * role_batches:
            return {role: np.stack(retained[start:start + role_batches])
                    for role, start in zip(ROLES, range(0, len(retained), role_batches), strict=True)}
    raise ValueError("first 64 training updates do not supply two disjoint complete probe roles")


def load_probe(root, work, authority, seed):
    read_pinned(HERE / "PROTOCOL.md", PROTOCOL_SHA256)
    admitted = json.loads(read_pinned(authority, AUTHORITY_SHA256))
    require((admitted["study"], admitted["archive_sha256"], admitted["training_sha256"],
             admitted["token_manifest_sha256"]) == (STUDY, ARCHIVE_SHA256, TRAINING_SHA256, TOKEN_MANIFEST_SHA256)
            and tuple(map(int, sorted(admitted["fits"]))) == SEEDS, "training authority has different sources or fit IDs")
    read_pinned(work / "training.json", TRAINING_SHA256)
    token_manifest = json.loads(read_pinned(root / "token-manifest.json", TOKEN_MANIFEST_SHA256))
    fits, streams = {}, []
    for arm in ARMS:
        expected = admitted["fits"][str(seed)][arm]
        training = json.loads(read_pinned(work / f"train-{seed}-{arm}.json", expected["training_receipt_sha256"]))
        fit = train_fit(training, seed, arm)
        require({str(age): stamp for age, stamp in fit["checkpoints"].items()} == expected["checkpoints"]
                and fit["identity"]["exposure_sha256"] == expected["exposure_sha256"],
                "checkpoint or exposure differs from the archive authority")
        fits[arm] = fit
    both = [{key: value for key, value in fit["identity"].items() if key != "arm"} for fit in fits.values()]
    require(both[0] == both[1] and (root / "model-sha256.txt").read_text() == both[0]["model_fingerprints"]
            and (root / "model-origin.txt").read_text().splitlines() == [MODEL, REVISION],
            "fit pair differs in its initialization, model, runtime or training data")
    for domain in DOMAINS:
        name = f"{domain}-train"
        path = root / (name + ".u32")
        require(digest(path) == token_manifest[name]["sha256"], f"the {domain} training stream differs")
        streams.append(np.memmap(path, mode="r", dtype="<u4"))
    plan = layout(streams, seed)
    exposure = schedule_digest(plan)
    require(exposure == both[0]["exposure_sha256"], "native training schedule did not reproduce")
    roles = select_windows(streams, plan, seed)
    pins = {"protocol_sha256": PROTOCOL_SHA256, "authority_sha256": AUTHORITY_SHA256,
            "archive_sha256": ARCHIVE_SHA256, "training_sha256": TRAINING_SHA256,
            "token_manifest_sha256": TOKEN_MANIFEST_SHA256, "exposure_sha256": exposure,
            "role_tokens_sha256": {role: sha256(windows.astype("<u4").tobytes()).hexdigest()
                                   for role, windows in roles.items()}}
    return Probe(roles, pins, fits)


if __name__ == "__main__":
    parser = ArgumentParser(description="Create training-only authority from the exact public archive")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = canonical(build_authority(args.archive))
    require(sha256(payload).hexdigest() == AUTHORITY_SHA256, "archive projection differs from the frozen authority")
    with args.out.open("xb") as output:
        output.write(payload)
    print(sha256(payload).hexdigest())
