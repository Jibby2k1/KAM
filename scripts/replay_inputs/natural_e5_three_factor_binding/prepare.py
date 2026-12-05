"""Authenticate English source panels and encode matched eight-view examples."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch

MANIFEST = "b3ccd15f43716a1be267313192628c8f365aed96463e4e39a22d731cdea2b309"
ROLES = {"train": 768, "validation": 160, "test": 102, "hotpot-unseen-train": 512}
CHOICE = ("Final choice rule: return the record assigned to the requested role.",
          "Final choice rule: return the record assigned to the other role.")
CELLS = np.asarray(list(product((0, 1), repeat=3)), dtype=np.int64)
SIGN = 1-2*CELLS
BATCH = 48


def packed(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def signed(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Bad registered digest for {path.name}")
    return json.loads(raw)


def words(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def source(manifest_path, inputs):
    manifest = signed(manifest_path, MANIFEST)
    roster, identity = {}, {}
    for name, n in ROLES.items():
        rows = signed(inputs/f"{name}.json", manifest["panel_sha256"][name])
        if len(rows) != n or [row["id"] for row in rows] != manifest["panels"][name]["group_ids"]:
            raise ValueError("Case role does not reproduce the source manifest")
        ids, aliases, passages = set(), set(), set()
        for row in rows:
            if len(row["keys"]) != 2:
                raise ValueError("Expected two frozen candidate articles")
            for key in row["keys"]:
                ids.add(key["id"])
                aliases.update(words(alias) for alias in key["aliases"])
                passages.add(words(key["passage"]))
        if len(ids) != 2*n:
            raise ValueError("Repeated article-source identities within a panel")
        identity[name] = (ids, aliases, passages)
        roster[name] = rows
    for first, second in combinations(identity, 2):
        if any(a & b for a,b in zip(identity[first], identity[second], strict=True)):
            raise ValueError("Exact source identity crossed a declared panel")
    return manifest, roster


def surface(row):
    views = {(item["role"], item["assignment"]): item for item in row["views"]}
    if set(views) != set(product((0, 1), repeat=2)) or len(row["views"]) != 4:
        raise ValueError("Expected four original crossed English views")
    orientation = views[0, 0]["gold"]
    if type(orientation) is not int or orientation not in (0, 1):
        raise ValueError("Original answer slot is invalid")
    prompts, gold = [], []
    for a,b,c in CELLS.tolist():
        base = views[a,b]
        if base["gold"] != (orientation^a^b) or not base["query"].strip():
            raise ValueError("Original grammar does not reproduce both factor flips")
        prompts.append(base["query"]+"\n"+CHOICE[c])
        gold.append(orientation^a^b^c)
    if len(set(prompts)) != 8:
        raise ValueError("The extra instruction did not give eight distinct views")
    return prompts, gold


class Encoder:
    def __init__(self, root, expected):
        from transformers import AutoModel, AutoTokenizer

        if any(sha(root / name) != value for name,value in expected.items()):
            raise ValueError("Frozen E5 assets differ")
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.model = AutoModel.from_pretrained(root, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, strings, field):
        result = []
        for start in range(0, len(strings), BATCH):
            batch = self.tokenizer([field+": "+value for value in strings[start:start+BATCH]],
                                   padding=True, truncation=False, return_tensors="pt")
            if batch.input_ids.shape[1] > 256:
                raise ValueError("Registered source exceeded the E5 token budget")
            hidden = self.model(**batch).last_hidden_state
            keep = batch.attention_mask.unsqueeze(-1)
            mean = (hidden*keep).sum(1)/keep.sum(1)
            result.append(torch.nn.functional.normalize(mean, dim=-1).cpu().numpy())
        return np.concatenate(result, axis=0)


def run(args):
    include = ("train", "validation") if args.phase == "fit" else ("test", "hotpot-unseen-train")
    if args.phase == "held":
        if not args.fit_lock or not args.fit_sha256:
            raise ValueError("A pre-held fit commitment is required before encoding")
        lock = signed(args.fit_lock, args.fit_sha256)
        if lock["study"] != "kam-natural-e5-three-factor-fit-v1" or lock["encoder_manifest"] != MANIFEST:
            raise ValueError("Wrong pre-held fit commitment")
    manifest, rows = source(args.manifest, args.inputs)
    # Only the selected phase is passed through the numeric encoder.
    model = Encoder(args.encoder, manifest["encoder"]["files"])
    args.output.mkdir(mode=0o700)
    result = {}
    for name in include:
        prompt, labels = zip(*(surface(row) for row in rows[name]), strict=True)
        queries = model.encode([view for family in prompt for view in family], "query")
        keys = model.encode([key["passage"] for row in rows[name] for key in row["keys"]], "passage")
        path = args.output/f"{name}.npz"
        np.savez(path, query=queries.reshape(len(prompt), 8, 384), keys=keys.reshape(len(prompt), 2, 384),
                 gold=np.asarray(labels, dtype=np.int64))
        result[name] = {"sha256": sha(path), "count": len(prompt)}
        print(name, len(prompt), flush=True)
    receipt = packed({"study": "kam-natural-e5-three-factor-features-v1", "encoder_manifest": MANIFEST,
                      "phase": args.phase, "panels": result, "fit_sha256": args.fit_sha256})
    (args.output/"features.safe.json").write_bytes(receipt)
    print(sha256(receipt).hexdigest(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit","held"))
    for key in ("manifest", "inputs", "encoder", "output", "fit-lock"):
        parser.add_argument(f"--{key}", type=Path, required=key != "fit-lock")
    parser.add_argument("--fit-sha256")
    run(parser.parse_args())
