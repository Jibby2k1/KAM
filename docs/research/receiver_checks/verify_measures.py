"""Cross-check the posted estimates with the archived pointwise identities."""
from hashlib import sha256
import json
from math import exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(stem):
    path = ROOT / (stem + "_RESULTS.json")
    return json.loads(path.read_text()), sha256(path.read_bytes()).hexdigest()


def check():
    online, key = load("ONLINE_FISHER")
    acc, _ = load("ONLINE_ACCOUNTING")
    rot, rot_key = load("FISHER_ROTATION")
    assert key == acc["parent_decision"] == rot["parent_decision"]
    assert online["result_sha256"] == rot["parent_results"] == acc["parent_results"]
    for age, row in acc["ages"].items():
        loss = online["trajectory"][age]["all"]
        for name, entry in row["heads_vs_scalar"].items():
            terms = {k: v["mean"] for k, v in entry.items()}
            predicted = terms["linear"] - terms["predictive_kl"] - terms["correction"]
            assert abs(predicted - terms["gain"]) < 1e-11
            assert abs(predicted - loss["frozen"]["nll"] + loss[name]["nll"]) < 1e-11
            assert abs(exp(loss[name]["nll"]) - loss[name]["perplexity"]) < 1e-10
        d = rot["ages"][age]
        gaps = d["full_gain_over"]
        rotated = [gaps[f"diag_r{i}"]["mean"] for i in range(1, 9)]
        assert abs(sum(rotated) / 8 - gaps["rotation_mean"]["mean"]) < 1e-11
        assert abs(gaps["rotation_mean"]["mean"] - gaps["diagonal"]["mean"] -
                   d["original_diagonal_gain_over_rotation_mean"]["mean"]) < 1e-11
    transfer, _ = load("FISHER_TRANSFER")
    assert transfer["online_decision"] == key and transfer["rotation_decision"] == rot_key
    tests = []
    for row in transfer["sources"].values():
        counts = row["targets"]
        assert counts["all"] == counts["hit"] + counts["miss"]
        for age in ("0", "128"):
            scores = row["ages"][age]
            for arm, value in scores["all"].items():
                total = sum(scores[k][arm]["nll"] * counts[k] for k in ("hit", "miss"))
                assert abs(total / counts["all"] - value["nll"]) < 1e-11
                if arm != "stock":
                    assert scores["miss"][arm]["nll"] == scores["miss"]["native"]["nll"]
        end = row["ages"]["128"]["all"]
        for arm, gap in row["full_gain_over"].items():
            assert abs(end[arm]["nll"] - end["full"]["nll"] - gap["mean"]) < 1e-11
            if arm in ("diagonal", "adam03"):
                passed = min(gap["by_seed"].values()) >= .0005 and gap["interval"][0] > 0
                assert passed == row["checks"][arm]
                tests.append(passed)
    assert len(tests) == 4 and all(tests) == transfer["passes"]
    channels, _ = load("BALANCED_CHANNEL")
    pay, _ = load("PAYROLL_VINTAGE")
    geometry, _ = load("NUMERICAL_DIRECTION")
    assert pay["admission"]["panel_sha256"] == channels["bls"]["panel_sha256"]
    assert geometry["panel"] == channels["sportsett"]["panel_sha256"]
    for ds in ("bls", "sportsett"):
        for mode in channels[ds]["results"].values():
            for layout in mode.values():
                for c in layout.values():
                    assert abs(c["I"]["mean"] - c["information_floor"]["mean"] -
                               c["information_gap"]["mean"]) < 1e-11
                    assert abs(c["G"]["mean"] - c["gain_ceiling"]["mean"] +
                               c["bias_penalty"]["mean"]) < 1e-11
                    assert sum(map(sum, c["phase_counts"])) == channels[ds]["examples"] * 3
                    assert c["gain_ceiling"]["mean"] <= log(2 * c["r"]["mean"], 2) + 1e-12
    for mode in geometry["results"].values():
        for layout in mode.values():
            for layer in layout.values():
                e = layer["effects"]
                for k, ratio in layer["recovery"].items():
                    if ratio is not None:
                        assert abs(ratio * e["full"]["mean"] - e[k]["mean"]) < 1e-12
                for name, entry in layer["comparisons"].items():
                    a, b = name.split("_minus_")
                    assert abs(e[a]["mean"] - e[b]["mean"] - entry["mean"]) < 1e-12
    print("The reported learning, channel and intervention identities agree.")


if __name__ == "__main__":
    check()
