"""Run python3 verify.py to check the four aggregate CSVs with the standard library.

The exported intervals and leave-one-group extrema are inputs to the decisions.
Rebuilding these statistics would require the original group-level observations.
"""
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = tuple(f"s{i}" for i in range(7311, 7317))
SITES = ("Godot", "OpenTelemetry", "Electron", "CCOS")
FAMILIES = ("Web", "Technical")
# Groups, windows, tokens. Every window has 64 target bytes.
SIZES = {
    "Web": (384, 1536, 33064), "Godot": (138, 500, 10812),
    "OpenTelemetry": (108, 416, 9301), "Electron": (83, 283, 6230),
    "CCOS": (99, 406, 8520),
}
SIZES["Technical"] = tuple(map(sum, zip(*(SIZES[s] for s in SITES))))
# Training arm names concatenate the fit and read codes. Each contrast sums
# the first tuple's losses and subtracts the second tuple's losses.
TRAINING = {
    "early": (("DNDN",), ("D1D1",)),
    "previous": (("DNDN",), ("D1D1",)),
    "current": (("D0D0",), ("D1D1",)),
    "two_back": (("D2D2",), ("D1D1",)),
    "projected": (("PNPN",), ("P1P1",)),
    "shape": (("D1D1",), ("P1P1",)),
    "removed": (("D1DN",), ("D1D1",)),
    "inference_only": (("DND1",), ("D1D1",)),
}
PATHS = {
    "current": ("C", "N"), "history": ("H", "N"),
    "current-history": ("C", "H"), "interaction": ("UN", "CH"),
    "value": ("V", "N"), "value-other": ("V", "W"), "value-key": ("V", "K"),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            f"{label}: found {actual}, expected {expected}")


def read(folder, name):
    with (ROOT / folder / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        table = csv.DictReader(f)
        columns = table.fieldnames or []
        require(len(set(columns)) == len(columns) and
                {c for c in columns if c[1:].isdigit() and c.startswith("s")} == set(SEEDS),
                f"{folder}/{name}: invalid columns or seed roster")
        for row in table:
            require(None not in row and all(row.values()), f"{folder}/{name}: malformed row")
            for key, value in row.items():
                if key not in {"panel", "arm", "fit", "read", "family", "contrast", "decision"}:
                    row[key] = float(value)
                    require(math.isfinite(row[key]), f"{folder}/{name}: invalid {key}")
            yield row


def scores(folder):
    training = folder == "training"
    arms = {(216, a) for a in "NUCHVKW"}
    if training:
        arms = {(s, a + a) for s in (64, 216) for a in ("DN", "D1", "D0", "D2", "PN", "P1")}
        arms.update({(216, "D1DN"), (216, "DND1")})
    unseen = {(p, step, a) for p in SIZES for step, a in arms}
    result = {}
    for r in read(folder, "scores"):
        p = r["panel"]
        arm = r["fit"] + r["read"] if training else r["arm"]
        key = (p, r.get("step", 216), arm)
        require(key in unseen, f"unexpected or duplicate score {key}")
        unseen.remove(key)
        require((r["groups"], r["windows"], r["tokens"]) == SIZES[p] and
                r["bytes"] == 64 * r["windows"], f"invalid denominators {key}")
        require(0 <= r["accuracy"] <= 1 and r["ppl"] >= 1 and
                min(r[s] for s in SEEDS) >= 0, f"invalid score {key}")
        close(r["bpb"], statistics.mean(r[s] for s in SEEDS), key)
        bpt = math.log2(r["ppl"])
        if training:
            close(r["bits_per_token"], bpt, key)
        if p != "Technical":
            close(bpt, r["bpb"] * r["bytes"] / r["tokens"], key)
        result[key] = dict(r, bits_per_token=bpt)
    require(not unseen, f"missing scores {unseen}")
    # Equal site weights, including a geometric mean of token perplexities.
    for step, arm in arms:
        for field in (*SEEDS, "bpb", "accuracy", "bits_per_token"):
            average = statistics.mean(result[s, step, arm][field] for s in SITES)
            close(result["Technical", step, arm][field], average, (step, arm, field))
    return result


def contrasts(folder, data, definitions):
    decisions = {}
    for r in read(folder, "contrasts"):
        family, name = r["family"], r["contrast"]
        key = (family, name)
        step = 64 if name == "early" else 216
        require(family in FAMILIES and name in definitions and key not in decisions and
                r.get("step", 216) == step, f"unexpected or duplicate contrast {key}")
        plus, minus = definitions[name]
        delta = []
        for seed in SEEDS:
            diff = math.fsum([data[family, step, arm][seed] for arm in plus] +
                             [-data[family, step, arm][seed] for arm in minus])
            close(r[seed], diff, (key, seed))
            delta.append(diff)
        mean = statistics.mean(delta)
        close(r["bpb"], mean, key)
        pos, neg = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
        require(r["positive"] == pos, f"incorrect sign count {key}")
        require(r["lower"] <= r["upper"] and r["min_omit"] <= mean <= r["max_omit"],
                f"invalid bounds {key}")
        status = "unresolved"
        if mean >= .002 and r["lower"] > 0 and pos >= 5 and r["min_omit"] > 0:
            status = "positive"
        if mean <= -.002 and r["upper"] < 0 and neg >= 5 and r["max_omit"] < 0:
            status = "negative"
        require(r["decision"] == status, f"incorrect decision {key}, expected {status}")
        decisions[key] = status
    require(len(decisions) == 2 * len(definitions), f"missing {folder} contrasts")
    return decisions


def main():
    train, paths = scores("training"), scores("paths")
    for panel in SIZES:
        for arm, reference in (("N", "D1D1"), ("U", "D1DN")):
            for field in (*SEEDS, "bpb", "bits_per_token", "accuracy"):
                close(paths[panel, 216, arm][field], train[panel, 216, reference][field],
                      (panel, arm, reference, field))
    for name, data, spec in (("training", train, TRAINING), ("paths", paths, PATHS)):
        calls = contrasts(name, data, spec)
        both = [c for c in spec if all(calls[f, c] == "positive" for f in FAMILIES)]
        print(f"{name}: {len(data)} scores, {len(calls)} decisions. Positive in both families: "
              + (", ".join(both) or "none"))
    print("PASS. Six paired seeds, equal site weights, shared controls and published gates.")
    print("Intervals and omission extrema were read from the aggregate tables.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, csv.Error) as error:
        raise SystemExit(f"FAIL. {error}") from None
