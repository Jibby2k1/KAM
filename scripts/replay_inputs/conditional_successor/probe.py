"""Opened-only causal successor choice probe with a frozen decoder and record list."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from analyze_gate import ETA, G, readings, tape_distribution
from materialize import book
from prepare import sha, tokenize
from prepare_held import BOOKS, MONTHS, minutes

ARMS = ("lexical", "geometry", "within_row_sham", "within_document_sham")
PANELS = ("dev", "england", "vanloon", "washington")
FEATURES = ("depth", "log_age", "long_suffix", "bag_8", "bag_24", "embed_8", "embed_24")


def numpy_data(path, locked_hash):
    if sha(path) != locked_hash:
        raise ValueError(f"changed source {path}")
    with np.load(path) as file:
        return dict(file)


def sources(root, name, tokenizer, held):
    if name == "dev":
        file = root / "openstax-switch/documents.json"
        assert sha(file) == held["original_text_sha256"][1]
        domains = json.loads(file.read_text())
        return {key: tokenize(tokenizer, text) for kind in ("economics", "philosophy")
                for key, text in domains[kind].items()}
    raw = root / "common-pretrained-identity/raw"
    manifest = held["domains"][name]["raw"]
    if name == "england":
        for month in MONTHS:
            assert sha(raw / f"{month}.html") == manifest[month]["sha256"]
        return {m: tokenize(tokenizer, minutes(raw / f"{m}.html")) for m in MONTHS}
    code, boundary = BOOKS[name]
    path = raw / f"{code}.txt"
    assert sha(path) == manifest[path.name]
    return book(path, boundary, tokenizer)


def histories(ids, positions, width):
    offsets = positions[..., None] + np.arange(-width, 0)
    return np.where(offsets >= 0, ids[np.maximum(0, offsets)], -1)


def embedding_means(tokens, embeddings):
    pooled = (embeddings[np.maximum(tokens, 0)] * (tokens >= 0)[..., None]).sum(-2)
    return pooled / np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-8)


def features(query, record, emb, depth, age):
    exact = query == record
    exact &= (query >= 0) & (record >= 0)
    actual = np.cumprod(exact[..., ::-1], axis=-1).sum(-1)
    if np.any(actual < depth):
        raise ValueError("reconstructed record failed suffix-depth check")
    output = [depth / 4, np.log1p(age / 8) / 4, np.minimum(actual, 24) / 24]
    for width in (8, 24):
        q, k = query[..., -width:], record[..., -width:]
        pairs = (q[..., :, None] == k[..., None, :]) & (q[..., :, None] >= 0)
        output.append((pairs.any(-1).sum(-1) + pairs.any(-2).sum(-1)) / (2 * width))
    for width in (8, 24):
        q = embedding_means(query[..., -width:], emb)
        k = embedding_means(record[..., -width:], emb)
        output.append(np.sum(q * k, axis=-1))
    return np.stack(output, axis=-1)


def materialize(tape, local, texts, embeddings):
    targets = tape["windows"][:, 65:]
    first = tape["value"][:, :-1]
    second = tape["second"][:, :-1]
    age = tape["age"][:, :-1].astype(np.int64)
    depth = tape["depth"][:, :-1].astype(np.int64)
    mask = (depth > 0) & (first == targets[:, :-1, None])
    shares = (second[..., None] == second[..., None, :]) & mask[..., None, :]
    different = mask.sum(-1) > (shares & mask[..., :, None]).sum(-1).max(-1)
    row, step = np.where(different)
    old = mask[row, step]
    scores = .75 * depth[row, step] - .40 * np.log1p(age[row, step] / 8)
    labels = targets[row, step + 1]
    values = second[row, step]
    right = (values == labels[:, None]) & old
    ids = np.repeat(tape["groups"], 64).reshape(-1, 64)
    groups = ids[row, step+1]
    fresh, hard, _, gate = readings(local, local, tape_distribution(tape), G[0], ETA[0])
    ft = np.zeros((*old.shape, len(FEATURES)))
    for group in sorted(set(tape["groups"])):
        idx = np.where(tape["groups"] == group)[0]
        text = texts[group]
        starts = {text[j:j+129].astype(np.uint16).tobytes(): j for j in range(0, len(text)-128, 64)}
        lookup = {i: starts[tape["windows"][i].astype(np.uint16).tobytes()] for i in idx}
        selected = np.flatnonzero(groups == group)
        for inds in np.array_split(selected, max(1, (len(selected)+255)//256)):
            if not len(inds):
                continue
            i, j = np.where(old[inds])
            take = inds[i]
            position = np.asarray([lookup[r] for r in row[take]]) + 65 + step[take]
            past = position - age[row[take], step[take], j]
            np.testing.assert_array_equal(text[past], first[row[take], step[take], j])
            np.testing.assert_array_equal(text[past+1], values[take, j])
            np.testing.assert_array_equal(text[position+1], labels[take])
            if np.any(past+1 >= position):
                raise ValueError("successor precedes neither query nor current target")
            ft[take, j] = features(histories(text, position, 24), histories(text, past, 24),
                                   embeddings, depth[row[take], step[take], j],
                                   age[row[take], step[take], j])
    branch = gate[row, step+1]
    base = (1-branch) * fresh[row, step+1]
    return dict(x=ft, mask=old, scores=scores, right=right, group=groups, all_groups=ids,
                gate=branch, base=base, full=hard, local=local.copy(), row=row, step=step+1, labels=labels,
                values=values)


def matrix(data, arm):
    x = data["x"]
    if arm == "lexical":
        return x[..., :2].copy()
    if arm == "geometry":
        return x.copy()
    x = x.copy()
    random = np.random.default_rng(53213)
    if arm == "within_row_sham":
        for row, active in enumerate(data["mask"]):
            x[row, active, 2:] = x[row, random.permutation(np.flatnonzero(active)), 2:]
    if arm == "within_document_sham":
        for group in sorted(set(data["group"])):
            rows, cols = np.where(data["mask"] & (data["group"] == group)[:, None])
            order = random.permutation(len(rows))
            x[rows, cols, 2:] = x[rows[order], cols[order], 2:]
    return x


def read(w, x, data, ix):
    z = np.einsum("nkd,d->nk", x, w)
    t = np.tanh(z)
    score = np.where(data["mask"][ix], data["scores"][ix] + 2*t, -np.inf)
    prob = np.exp(score - score.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    right = data["right"][ix]
    q = (prob * right).sum(1)
    p = data["base"][ix] + data["gate"][ix] * q
    return p, prob, t, q


def train(x, data, ix):
    xx = x[ix]
    def objective(w):
        p, prob, t, q = read(w, xx, data, ix)
        dlogit = (q[:, None] - data["right"][ix]) * prob * (data["gate"][ix]/p)[:, None]
        grad = np.einsum("nk,nkd->d", dlogit * 2*(1-t*t), xx) / len(ix)
        return -np.log(p).mean() + .01*np.square(w).mean(), grad + (.02/len(w))*w
    result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 200})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def outcome(w, x, d, ix):
    pred, prob, _, _ = read(w, x[ix], d, ix)
    values = d["values"][ix]
    class_mask = (values[:, :, None] == values[:, None, :])
    grouped = (class_mask * prob[:, None, :]).sum(-1)
    grouped = np.where(d["mask"][ix], grouped, -1.)
    best = grouped.argmax(-1)
    return np.stack((pred, np.take_along_axis(grouped, best[:, None], 1)[:, 0],
                     values[np.arange(len(ix)), best] == d["labels"][ix]), axis=1)


def summarize(d, predictions):
    full = d["full"]
    locations = (d["row"], d["step"])
    right = d["right"].any(-1)
    y = {}
    for arm, scores in predictions.items():
        revised = full.copy()
        revised[locations] = np.where(right, scores[:, 0], full[locations])
        if arm == "fixed":
            np.testing.assert_allclose(scores[:, 0], full[locations], rtol=1e-12, atol=0)
            revised = full.copy()
        outside = np.ones(full.shape, dtype=bool)
        outside[d["row"][right], d["step"][right]] = False
        np.testing.assert_array_equal(revised[outside], full[outside])
        nll = -np.log(revised)
        gain = np.log(revised/full)
        groups = d["all_groups"]
        table = {g: [int((groups == g).sum()), float(gain[groups == g].sum())] for g in sorted(set(groups.ravel()))}
        x = scores[right]
        bins = []
        for lo, hi in zip((0., .4, .6, .8), (.4, .6, .8, 1.00001)):
            chosen = x[(x[:, 1]>=lo) & (x[:, 1]<hi)]
            if len(chosen):
                bins.append(dict(lo=lo, hi=min(hi, 1.), n=len(chosen), confidence=float(chosen[:,1].mean()),
                                 accuracy=float(chosen[:,2].mean())))
        y[arm] = dict(nll=float(nll.mean()), perplexity=float(np.exp(nll.mean())), gain=float(gain.mean()),
                      available_accuracy=float(x[:, 2].mean()), bins=bins, groups=table)
    ceiling = np.where(right, d["base"] + d["gate"], full[locations])
    return dict(targets=full.size, ambiguous=len(right), available=int(right.sum()),
                plain_nll=float(-np.log(d["local"]).mean()),
                oracle_gain=float(np.log(ceiling/full[locations]).sum()/full.size), arms=y)


def interval(panels, arm, cmp):
    rng = np.random.default_rng(482221)
    totals, counts = np.zeros(10000), np.zeros(10000)
    for p in panels:
        a, b = (p["arms"][k]["groups"] for k in (arm, cmp))
        xy = np.asarray([(a[g][0], a[g][1]-b[g][1]) for g in sorted(a)])
        draws = rng.integers(len(xy), size=(10000, len(xy)))
        counts += xy[draws, 0].sum(-1)
        totals += xy[draws, 1].sum(-1)
    return np.quantile(totals/counts, [.025,.975]).tolist()


def run(root):
    common = root / "common-pretrained-identity"
    cross = root / "gate-factorial"
    joint = root / "retained-joint"
    model = root / "subword-occurrence-write/model"
    capture_dir = common/"seed-881431"
    held = json.loads((common/"held-source.json").read_text())
    held_capture = json.loads((capture_dir/"held.json").read_text())
    dev_receipt = json.loads((joint/"fit-source.json").read_text())
    dev_capture = json.loads((cross/"pretrained-capture.json").read_text())
    assert sha(model/"tokenizer.json") == "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
    assert sha(model/"model.safetensors") == "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    embeddings = load_file(model/"model.safetensors")["transformer.wte.weight"]
    fitted = {}
    panels = {}
    fit_weights = {}
    for name in PANELS:
        is_dev = name == "dev"
        tape = numpy_data((joint if is_dev else common)/f"{name}.npz",
                          (dev_receipt if is_dev else held)["domains"][name]["sha256"])
        capture = numpy_data((cross/"pretrained-dev.npz" if is_dev else capture_dir/f"held-{name}.npz"),
                             (dev_capture if is_dev else held_capture)["domains"][name]["sha256"])
        if not is_dev:
            np.testing.assert_array_equal(np.repeat(tape["groups"],64),capture["groups"])
        logp = capture["logp"] if is_dev else -capture["initial_plain"]
        local = np.exp(logp.astype(np.float64).reshape(-1,64))
        d = materialize(tape, local, sources(root, name, tokenizer, held), embeddings)
        full = np.arange(len(d["group"]))
        estimates = {"fixed": outcome(np.zeros(d["x"].shape[-1]), d["x"], d, full)}
        for arm in ARMS:
            x = matrix(d, arm)
            if is_dev:
                pred = np.empty((len(full),3))
                fit_weights[arm] = {}
                for group in sorted(set(d["group"])):
                    selected = d["group"] == group
                    fit = train(x, d, full[~selected])
                    fit_weights[arm][group] = fit.tolist()
                    pred[selected] = outcome(fit, x, d, full[selected])
                fitted[arm] = train(x,d,full)
                estimates[arm] = pred
            else:
                estimates[arm] = outcome(fitted[arm], x, d, full)
        panels[name] = summarize(d, estimates)
    contrasts = {}
    for tag, domains in [("dev", ["dev"]), ("england", ["england"]), ("books", list(PANELS[2:]))]:
        panel = [panels[name] for name in domains]
        contrasts[tag] = {}
        for arm, cmp in [(arm,"fixed") for arm in ARMS] + [("geometry","lexical")]:
            total = sum(x["targets"] for x in panel)
            gain = sum(x["targets"]*(x["arms"][arm]["gain"]-x["arms"][cmp]["gain"]) for x in panel)/total
            contrasts[tag][f"{arm}_over_{cmp}"] = dict(gain=gain, ci95=interval(panel, arm, cmp))
    dev = contrasts["dev"]
    advance = (dev["geometry_over_fixed"]["gain"] >= .00025
               and dev["geometry_over_lexical"]["gain"] >= .00025
               and dev["geometry_over_fixed"]["ci95"][0] > 0
               and all(contrasts[p]["geometry_over_fixed"]["gain"] > 0 for p in ("england","books")))
    return dict(advance=advance, panels=panels, contrasts=contrasts, feature_order=FEATURES,
                full_dev_weights={k: v.tolist() for k,v in fitted.items()}, loo_weights=fit_weights)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = run(args.prior_root)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
