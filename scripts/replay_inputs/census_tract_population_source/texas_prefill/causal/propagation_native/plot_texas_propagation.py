"""Render the authenticated Texas propagation aggregate without case data."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


RECEIPT_SHA = "eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5"
PROTOCOL = "023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b"
INK, SUBTLE, GRID = "#1e2a3a", "#536479", "#e4ebef"
PRESERVE, RESTORE, SLATE = "#00766c", "#a54d2b", "#476a87"
PRIMARY = ("S_target_colon", "S_target_colon_minus_menu", "S_colon_target_minus_generic",
           "N_target_colon", "N_target_colon_minus_menu", "N_colon_target_minus_generic")
PRIMARY_LABELS = ("Colon effect", "Colon minus menu C", "Target minus nontarget")
GROUPS = ("answer_prefix_colon", "last_menu_token")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def safe_count(value, denominator):
    n = value["numerator"]
    require(type(n) is int and type(value["denominator"]) is int and value["denominator"] == denominator
            and 0 <= n <= denominator and isclose(n/denominator, value["fraction"], abs_tol=1e-12),
            "inconsistent switch numerator or denominator in the verified aggregate")
    return n


def read_result(path):
    exact = path.read_bytes()
    require(sha256(exact).hexdigest() == RECEIPT_SHA, "figure input must be the published, authenticated Texas aggregate")
    body = json.loads(exact)
    require(body["study"] == "kam-census-texas-propagation-owner-grade-v1" and body["protocol_sha256"] == PROTOCOL
            and body["grade_job"] == "54273371" and body["native_array_job"] == "54272270"
            and body["all_native_shards_authenticated_before_labels"] is True
            and body["individual_records_exported"] is body["confirmation_opened"] is False,
            "source result is not the complete safe propagation grade")
    a = body["analysis"]
    require(a["counties"] == 24 and a["target_pairs"] == 864 and a["equal_target_pairs"] == 432
            and a["eligible_pair_subset_used"] is False and a["baseline"]["all_pass"] is True
            and set(a["primary"]) == set(PRIMARY) and a["bootstrap"]["family"] == list(PRIMARY), "wrong registered result family")
    fixed = []
    for key in PRIMARY:
        row = a["primary"][key]
        point, (lo, hi) = row["mean_native_logits"], row["simultaneous_ci95"]
        require(all(isfinite(x) for x in (point, lo, hi)) and 0. < lo <= point <= hi and point >= .25,
                "invalid simultaneous registered contrast in verified input")
        fixed.append((point, lo, hi))
    colon, menu = (a["all_signed_target_edges"]["target"][key] for key in GROUPS)
    denominator = a["target_pairs"]
    full = a["baseline"]["early_target_two_way_count"]
    require(full == safe_count(colon["switches"]["established"], denominator)
            == safe_count(menu["switches"]["established"], denominator), "inconsistent complete early result")
    preserved = safe_count(colon["switches"]["preserve_from_stock"], denominator)
    menu_preserved = safe_count(menu["switches"]["preserve_from_stock"], denominator)
    restored = safe_count(colon["switches"]["conditional_on_established"]["restore_established"], full)
    require(restored == safe_count(colon["switches"]["restore_established"], denominator), "restoration must use the same numerator")
    menu_restored = safe_count(menu["switches"]["conditional_on_established"]["restore_established"], full)
    require(menu_restored == safe_count(menu["switches"]["restore_established"], denominator), "menu rescue denominator drift")
    means = colon["mean_paired_effects"]
    margins = [means[f"corner_{corner}"] for corner in ("00", "10", "01", "11")]
    require(all(isfinite(x) for x in margins) and isclose(margins[3]-margins[0], means["full_early"], abs_tol=1e-12)
            and isclose(margins[2]-margins[0], means["complement_only"], abs_tol=1e-12)
            and isclose(margins[1]-margins[0], fixed[0][0], abs_tol=1e-12)
            and isclose(margins[3]-margins[2], fixed[3][0], abs_tol=1e-12), "inconsistent represented four-corner margins")
    return {"primary": fixed, "all_count": denominator, "established_count": full,
            "preserved": preserved, "menu_preserved": menu_preserved,
            "restored": restored, "menu_restored": menu_restored, "margins": margins,
            "full_effect": means["full_early"], "complement_effect": means["complement_only"]}


def clean(axis):
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)


def panel_title(figure, x, y, label):
    figure.text(x, y, label, color=INK, fontsize=13, fontweight="bold", va="top")


def interval_panel(figure, data):
    panel_title(figure, .043, .909, "A  Registered margin effects")
    figure.text(.044, .866, "Simultaneous paired 95% intervals · dashed line marks +0.25 logits",
                fontsize=8.4, color=SUBTLE)
    axis = figure.add_axes((.214, .440, .319, .402))
    clean(axis)
    axis.set_xlim(-.12, 8.20)
    axis.set_ylim(-.55, 6.65)
    axis.set_xticks(range(0, 9, 2))
    axis.set_yticks((5.35, 4.53, 3.71, 1.72, .90, .08), PRIMARY_LABELS*2)
    axis.tick_params(axis="y", pad=9, labelsize=9.3)
    axis.set_xlabel("Donor-answer margin shift (logits)", color=SUBTLE, labelpad=8)
    axis.grid(axis="x", color=GRID, linewidth=.7)
    axis.axvline(0., color="#8a9bac", linewidth=.85)
    axis.axvline(.25, color="#8396a3", linewidth=.95, linestyle=(0, (2.4, 2.4)))
    axis.axhline(3.11, color=GRID, linewidth=.85)
    axis.text(-.535, 6.20, "Preserve edited colon", transform=axis.get_yaxis_transform(), va="center",
              color=PRESERVE, fontweight="bold", fontsize=10)
    axis.text(-.535, 2.57, "Restore stock colon", transform=axis.get_yaxis_transform(), va="center",
              color=RESTORE, fontweight="bold", fontsize=10)
    for i, (position, (point, lo, hi)) in enumerate(zip(axis.get_yticks(), data["primary"], strict=True)):
        color, shape = (PRESERVE, "o") if i < 3 else (RESTORE, "D")
        axis.errorbar(point, position, xerr=[[point-lo], [hi-point]], color=color, marker=shape,
                      markersize=4.7, linestyle="none", linewidth=1.45, capsize=3.2)
        axis.text(hi+.21, position, f"{point:+.2f}", fontsize=9.1, color=color, va="center", fontweight="bold")


def rate_block(figure, y, title, names, counts, denominator, colors):
    figure.text(.578, y+.111, title, fontsize=10.1, fontweight="bold", color=INK)
    axis = figure.add_axes((.752, y, .157, .100))
    clean(axis)
    axis.set_xlim(0., 1.)
    axis.set_ylim(-.55, len(names)-.40)
    axis.set_xticks([])
    axis.set_yticks([])
    for pos, label, count, color in zip(range(len(names)-1, -1, -1), names, counts, colors, strict=True):
        axis.barh(pos, 1., color=GRID, height=.48)
        p = count/denominator
        if p:
            axis.barh(pos, p, color=color, height=.48)
        else:
            axis.plot((0., 0.), (pos-.23, pos+.23), color=color, linewidth=1.6, clip_on=False)
        axis.text(-.96, pos, label, transform=axis.get_yaxis_transform(), va="center", fontsize=9.5, color=INK)
        axis.text(1.12, pos, f"{count}/{denominator}", transform=axis.get_yaxis_transform(),
                  va="center", fontsize=9.5, color=INK, fontweight="bold")


def switch_panel(figure, data):
    panel_title(figure, .578, .909, "B  Exact two-way answer choices")
    rate_block(figure, .682, f"All {data['all_count']} target-changing pairs", ("Full early edit", "Colon alone", "Menu C alone"),
               (data["established_count"], data["preserved"], data["menu_preserved"]), data["all_count"], (SLATE, PRESERVE, SLATE))
    rate_block(figure, .490, f"Among {data['established_count']} established switches", ("Restore colon", "Restore menu C"),
               (data["restored"], data["menu_restored"]), data["established_count"], (RESTORE, SLATE))
    figure.text(.578, .421, f"Colon restoration returned both host answers on {data['restored']}/{data['all_count']} overall.",
                fontsize=8.45, color=SUBTLE)


def corner_panel(figure, data):
    panel_title(figure, .043, .343, "C  Donor versus host margin in the four colon states")
    axis = figure.add_axes((.108, .103, .844, .183))
    clean(axis)
    axis.set_xlim(-.59, 3.59)
    axis.set_ylim(-20., 12.)
    axis.set_yticks((-16, -8, 0, 8))
    axis.tick_params(axis="both", labelsize=9.1)
    axis.set_ylabel("Mean logits", color=SUBTLE, labelpad=8)
    axis.set_xticks(range(4), ("Stock", "Edited colon only", "Restore stock colon\non edited context", "Full early edit"))
    axis.grid(axis="y", color=GRID, linewidth=.7)
    axis.axhline(0., color="#8797a6", linewidth=1.)
    for i, (p, color) in enumerate(zip(data["margins"], ("#75879b", PRESERVE, RESTORE, SLATE), strict=True)):
        axis.bar(i, p, width=.46, color=color)
        axis.text(i, p+(1.1 if p >= 0. else -1.1), f"{p:+.2f}", ha="center", va="bottom" if p >= 0. else "top",
                  color=color, fontsize=9.6, fontweight="bold")
    figure.text(.043, .018,
                f"Relative to stock, the edited complement contributes {data['complement_effect']:+.2f} logits and the full early edit {data['full_effect']:+.2f}.",
                color=SUBTLE, fontsize=8.7)


def plot(data, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.unicode_minus": True})
    figure = plt.figure(figsize=(11.7, 7.1), facecolor="white")
    figure.text(.043, .971, "Frozen Llama 3 8B Instruct · layer 8 source edits · layer 16 state copies · 24 independent Texas counties",
                color=SUBTLE, fontsize=10.15, va="top")
    interval_panel(figure, data)
    switch_panel(figure, data)
    corner_panel(figure, data)
    figure.savefig(output.with_suffix(".png"), dpi=300, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                       "Title": "Texas propagation across two fixed decoder positions"})
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_aggregate", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    plot(read_result(args.safe_aggregate), args.output_stem)


if __name__ == "__main__":
    main()
