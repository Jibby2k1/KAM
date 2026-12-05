"""Compare matched direct and signed updates on sealed GDP forecast revisions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import tape_digest
from reference import exchange, group_weights, load

SEEDS = (92731, 92737, 92753, 92761, 92767)
AGES = (0, 16, 64, 128, 256)
ARMS = ("gru_blind", "gru_audit", "signed_blind", "signed_audit")
BATCH = 96


class Reader(nn.Module):
    def __init__(self, signed, blind):
        super().__init__()
        self.signed = signed
        self.blind = blind
        self.history = nn.GRU(5, 12, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(12 + 6 + 6 + 2, 16), nn.Tanh())
        self.head = nn.Linear(16, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def parts(self, history, quotes, signed, common, side):
        if self.blind:
            history = torch.cat((history[..., :1], torch.zeros_like(history[..., 1:])), dim=-1)
        n, _, t, d = history.shape
        _, end = self.history(history.reshape(2 * n, t, d))
        end = end[0].reshape(n, 2, -1)
        x = torch.cat((end, quotes, common[:, None, :].expand(-1, 2, -1),
                       side[..., None], signed[..., None]), dim=-1)
        read = self.head(self.trunk(x))
        coefficient = torch.tanh(read[..., 1])
        support = signed if self.signed else torch.ones_like(signed)
        return read[..., 0], coefficient, support

    @staticmethod
    def combine(base, coefficient, support):
        source_scores = base + coefficient * support
        return source_scores[:, 0] - source_scores[:, 1]

    def forward(self, *args):
        return self.combine(*self.parts(*args))


def initialize(arm, seed, device):
    torch.manual_seed(seed)
    return Reader(arm.startswith("signed"), arm.endswith("blind")).to(device)


def inputs(data, device):
    return tuple(torch.as_tensor(data[k], device=device)
                 for k in ("history", "quotes", "signed", "common", "side"))


def serialize(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def state_hash(model):
    h = sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(root, output, fold, seed, device):
    train = load(root, "train", fold)
    stream_seed = np.random.SeedSequence((1996042, fold, seed))
    rng = np.random.default_rng(stream_seed)
    batch = rng.choice(len(train["q"]), size=(AGES[-1], BATCH), p=group_weights(train["q"]))
    train_x = inputs(train, device)
    train_y = torch.as_tensor(train["labels"][:, 0], device=device)
    output.mkdir(parents=True, exist_ok=True)
    schedule = torch.as_tensor(batch, device=device)
    ledger = {"seed": seed, "fold": fold, "tape_sha256": tape_digest(train),
              "schedule_sha256": sha256(batch.tobytes()).hexdigest(), "targets": int(batch.size),
              "device": str(device), "arms": {}}
    for arm in ARMS:
        learner = initialize(arm, seed, device)
        optimizer = torch.optim.AdamW(learner.parameters(), lr=.002, weight_decay=.01)
        ckpts = {}
        ledger["arms"][arm] = {"initial_sha256": state_hash(learner),
                               "parameters": sum(x.numel() for x in learner.parameters()),
                               "ages": ckpts}
        for update in range(AGES[-1] + 1):
            if update in AGES:
                path = output / f"{arm}-{update}.pt"
                torch.save({"model": learner.state_dict(), "update": update}, path)
                ckpts[update] = sha256(path.read_bytes()).hexdigest()
            if update == AGES[-1]:
                break
            ix = schedule[update]
            z = learner(*(x[ix] for x in train_x))
            loss = nn.functional.binary_cross_entropy_with_logits(z, train_y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.)
            optimizer.step()
    assert len({v["parameters"] for v in ledger["arms"].values()}) == 1
    assert len({v["initial_sha256"] for v in ledger["arms"].values()}) == 1
    serialize(output / "fit.json", ledger)


@torch.inference_mode()
def evaluate(root, output, fold, seed, device):
    test = load(root, "test", fold)
    hist_swapped, selected = exchange(test, matched=True)
    all_swapped, _ = exchange(test)
    native = inputs(test, device)
    opposite = inputs(hist_swapped, device)
    whole = inputs(all_swapped, device)
    receipt = (output / "fit.json").read_bytes()
    ledger = json.loads(receipt)
    assert (ledger["seed"], ledger["fold"]) == (seed, fold)
    scores = {"matched": selected}
    for arm in ARMS:
        reader = initialize(arm, seed, device).eval()
        for age in AGES:
            checkpoint = output / f"{arm}-{age}.pt"
            assert sha256(checkpoint.read_bytes()).hexdigest() == ledger["arms"][arm]["ages"][str(age)]
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            assert saved["update"] == age
            reader.load_state_dict(saved["model"])
            b, c, s = reader.parts(*native)
            z = reader.combine(b, c, s)
            scores[f"{arm}:{age}"] = z.cpu().numpy()
            if age != AGES[-1] or arm.endswith("blind"):
                continue
            b2, c2, s2 = reader.parts(*opposite)
            assert torch.equal(s, s2)
            # The same output components see both histories. Substitutions change one component.
            intervention = {"history_swap": reader.combine(b2, c2, s),
                            "all_swap": reader(*whole),
                            "insert_coefficient": reader.combine(b, c2, s),
                            "undo_coefficient": reader.combine(b2, c, s),
                            "erase_coefficient": reader.combine(b, torch.zeros_like(c), s),
                            "coefficient": c}
            for key, value in intervention.items():
                scores[f"{arm}:{key}"] = value.cpu().numpy()
            flipped = reader(*(x.flip(1) if i != 3 else x for i, x in enumerate(native)))
            torch.testing.assert_close(z, -flipped, rtol=1e-5, atol=2e-6)
    for arm in ARMS[1:]:
        assert np.array_equal(scores[f"{arm}:0"], scores[f"{ARMS[0]}:0"])
    np.savez_compressed(output / "held.npz", **scores)
    serialize(output / "held.json", {"fit_sha256": sha256(receipt).hexdigest(),
                                      "tape_sha256": tape_digest(test)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "held"))
    parser.add_argument("tapes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fold", type=int, choices=range(4))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    operation = fit if a.phase == "fit" else evaluate
    operation(a.tapes, a.output / f"{a.fold}-{a.seed}", a.fold, a.seed, torch.device(a.device))
