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
    check_additional()
    check_confirm()
    print("The reported learning, channel and intervention identities agree.")


def check_additional():
    from itertools import product
    transfer, key = load("FISHER_TRANSFER")
    head, prior = load("ONLINE_FISHER")
    split, _ = load("SUPPORT_SPLIT")
    assert split["parent"] == key and split["max_drift"] < 1e-9
    names = ("binary", "inside", "outside")
    for role, row in split["scores"].items():
        scores = transfer["sources"][role]
        assert row["targets"] == scores["targets"]["all"]
        assert row["dates"] == scores["dates"] and row["max_error"] < 1e-10
        base = scores["ages"]["128"]["all"]["stock"]["nll"]
        effects = row["effects"]
        for bits in product("01", repeat=3):
            gain = sum(effects[name]["mean"] for name, bit in zip(names, bits) if bit == "1")
            ref = base - effects["renormalization"]["mean"] - gain
            assert abs(log(row["ppl"]["".join(bits)]) - ref) < 1e-9
        for k in names:
            z = row["contrast"][k]
            contrast = effects[k]["mean"] - sum(effects[j]["mean"] for j in names if j != k)
            assert abs(z["mean"] - contrast) < 1e-12
            passes = (min(effects[k]["by_seed"].values()) > 0 and
                      min(z["by_seed"].values()) > 0 and z["interval"][0] > 0)
            assert passes == row["passes"][k]
    assert split["dominant"] == [k for k in names if all(t["passes"][k] for t in split["scores"].values())]

    curvature, _ = load("HIT_CURVATURE")
    assert curvature["online_decision"] == prior and curvature["transfer_decision"] == key
    assert curvature["native_misses_exact"] and curvature["passes"] == all(curvature["criteria"].values())
    for k, v in curvature["primary"].items():
        assert (min(v["by_seed"].values()) >= .0005 and v["interval"][0] > 0) == curvature["criteria"][k]
    for age, row in [*curvature["web"].items(), *curvature["descriptive"].items()]:
        loss = row["losses"]
        sham = sum(loss[f"perm_{j}"]["nll"] for j in range(1,9))/8
        assert abs(loss["sham_mean"]["nll"] - sham) < 1e-11
        for k, v in row["observed_gain_over"].items():
            assert abs(loss[k]["nll"] - loss["observed"]["nll"] - v["mean"]) < 1e-11
        for k, terms in row["observed_minus_control_terms"].items():
            net = terms["linear"]["mean"] - terms["predictive_kl"]["mean"] - terms["correction"]["mean"]
            assert abs(row["observed_gain_over"][k]["mean"] - net) < 1e-10
        ref = (head["trajectory"][age]["all"] if age in head["trajectory"]
               else transfer["sources"][age]["ages"]["128"]["all"])
        for k in ("full", "diagonal", "native", "stock"):
            assert abs(ref[k]["nll"] - loss[k]["nll"]) < 1e-7

    rewrite, _ = load("RESIDUAL_TRANSPORT")
    original, base_key = load("NUMERICAL_DIRECTION")
    assert rewrite["parent"] == base_key and rewrite["panel"] == original["panel"]
    assert rewrite["held_group_sizes"] == original["held_group_sizes"]
    assert rewrite["primary_depth"] == 28 and rewrite["exact_replay_case_mode_order_seeds"] == 288
    tests = []
    for mode, layouts in rewrite["results"].items():
        for order, row in layouts.items():
            orig = original["results"][mode][order]["24"]["effects"]
            for k in ("complement", "full"):
                assert abs(orig[k]["mean"] - row[k]["mean"]) < 1e-11
            drop = row["complement"]["mean"]
            for j, v in row["trajectory"].items():
                calc = v["numerator_effect"]["mean"] + v["scale_effect"]["mean"]
                assert abs(calc - v["ideal_effect"]["mean"]) < 1e-10
                if j == "32":
                    assert abs(drop - calc - row["final_rounding"]["mean"]) < 1e-10
            for layer, v in row["interventions"].items():
                assert abs(v["removal"]["mean"] + v["without_axis"]["mean"] - drop) < 1e-11
                x = v["projected_minus_permuted"]
                assert abs(x["mean"] + v["permuted"]["mean"] - v["projected"]["mean"]) < 1e-11
                for k in ("removal", "projected"):
                    assert abs(drop * v["recovery"][k] - v[k]["mean"]) < 1e-11
                if layer == "28":
                    passed = (drop > 0 and min(v["recovery"].values()) >= .5 and x["mean"] > .25
                              and x["interval"][0] > 0 and min(x["seeds"]) > 0)
                    assert passed == row["passes"]
                    tests.append(passed)
    assert len(tests) == 4 and all(tests) == rewrite["passes"]


def check_confirm():
    confirm, key = load("SPLIT_CONFIRM")
    audit, _ = load("SRON_SENSITIVITY")
    split, source = load("SUPPORT_SPLIT")
    assert confirm["source"]["split"] == source and audit["parent"] == key
    assert audit["post_result"] and audit["dates"] == confirm["source"]["groups"]
    assert confirm["receiver_updates"] == 0 and confirm["exact_misses_vs_normalized_stock"]
    counts = confirm["targets"]
    assert counts["hit"] + counts["miss"] == counts["all"] == confirm["source"]["targets"]
    levels, gaps = confirm["levels"], confirm["gain_per_total_target"]
    main = confirm["main"]
    for arm, v in levels["all"].items():
        assert abs(exp(v["nll"]) - v["perplexity"]) < 1e-10
        subtotal = sum(levels[k][arm]["nll"] * counts[k] for k in ("hit", "miss"))
        assert abs(subtotal/counts["all"] - v["nll"]) < 1e-11
        if arm.endswith("_stock"):
            assert levels["miss"][arm] == levels["miss"]["stock"]
        if arm == main:
            continue
        diff = v["nll"] - levels["all"][main]["nll"]
        assert abs(gaps["all"][arm]["mean"] - diff) < 1e-11
        assert abs(audit["comparisons"][arm]["mean"] - diff) < 1e-11
        assert abs(gaps["hit"][arm]["mean"] + gaps["miss"][arm]["mean"] - diff) < 1e-11
    parts = confirm["original_full_minus_stock_terms"]
    assert abs(gaps["all"]["stock"]["mean"] - parts["inside"]["mean"]) < 1e-11
    assert abs(gaps["all"]["full"]["mean"] + parts["binary"]["mean"] + parts["outside"]["mean"]) < 1e-11
    for arm in ("stock", "full"):
        c = confirm["primary"][arm]
        assert c == gaps["all"][arm]
        assert confirm["criteria"][arm] == (min(c["by_seed"].values()) >= .005 and c["interval"][0] > 0)
        for omission, n in (("omit_month", "months"), ("omit_date", "dates")):
            z = audit["comparisons"][arm][omission]
            assert (z["min_any_seed"] >= .005) == (z["pass_seed_groups"] == audit[n])
    assert confirm["passes"] == all(confirm["criteria"].values())


if __name__ == "__main__":
    check()
