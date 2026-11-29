#!/usr/bin/env python3
"""Audit and summarize head-level evidence mass for fixed-suffix width changes."""
import argparse
from pathlib import Path

import numpy as np

from audit_kam_native_displayed_witnesses import TRACE_PROTOCOL
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import MASS_GROUPS as GROUPS, MASS_LAYERS as LAYERS, MASS_MEASURES as MEASURES
from kam_native_attention_protocols import MASS_PROTOCOL as PROTOCOL, MASS_READERS as POLICIES
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import GROUNDED, receipts

WIDTHS = ("1024", "8192")


def group_summary(values):
    rows = {}
    for j, label in enumerate(GROUPS):
        dense, kept = map(float, values[j])
        rows[label] = {"dense_mass": dense, "retained_mass": kept,
                       "retained_fraction_of_group_mass": kept / dense if dense else None}
    return rows


def summarize(work):
    targets = work / "compact-prefix-attention-targets.json"
    fixture = read(targets)
    assert fixture["protocol"] == TRACE_PROTOCOL and fixture["added_reference_tokens"] == 7168
    assert len(fixture["cases"]) == 64 and sum(c["depth"] == 2 for c in fixture["cases"]) == 32
    families = np.asarray([c["family"] for c in fixture["cases"]])
    fit, _, _ = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    hashes = {targets.stem: digest(targets)}
    outcomes, effects, conditioning = {}, {}, {}
    for reader in POLICIES:
        cells = {width: [] for width in WIDTHS}
        heads = {width: [] for width in WIDTHS}
        for seed in SEEDS:
            path = work / f"compact-prefix-mass-{seed}-{GROUNDED}-{reader}.json"
            hashes[path.stem] = digest(path)
            raw = read(path)
            ckpt = fit[seed, GROUNDED]
            assert raw["fit_protocol"] == ckpt["protocol"]
            assert all(raw[k] == v for k, v in ckpt.items() if k != "protocol")
            assert (raw["protocol"], raw["reader"], raw["target_sha256"]) == (PROTOCOL, reader, digest(targets))
            assert raw["audit_dtype"] == "float32"
            assert tuple(raw["groups"]) == GROUPS and tuple(raw["measures"]) == MEASURES
            for width in WIDTHS:
                one = raw["widths"][width]
                assert one["exact_instrumentation_logits"] == 513024
                row = np.asarray(one["case_by_layer"])
                head = np.asarray(one["head_mean"])
                assert row.shape == (64, LAYERS, len(GROUPS), len(MEASURES))
                assert head.shape == (LAYERS, 32, len(GROUPS), len(MEASURES))
                assert np.all((0 <= row) & (row <= 1 + 1e-6)) and np.isfinite(head).all()
                assert np.allclose(head.mean(axis=1), row.mean(axis=0), atol=1e-6)
                if reader == "flash":
                    assert np.array_equal(row[..., 0], row[..., 1])
                if width == "1024":
                    assert not row[:, :, GROUPS.index("added_reference"), :].any()
                cells[width].append(row)
                heads[width].append(head)
        cases = {width: np.stack(row) for width, row in cells.items()}
        outcomes[reader] = {}
        for width, values in cases.items():
            layer_mean = values.mean(axis=(0, 1))
            outcomes[reader][width] = {"overall": group_summary(layer_mean.mean(axis=0)),
                "by_layer": [group_summary(data) for data in layer_mean],
                "head_means": np.stack(heads[width]).mean(axis=0).tolist()}
        delta = (cases["1024"] - cases["8192"]).mean(axis=2)
        discarded = (cases["8192"][..., 0] - cases["8192"][..., 1]) - (cases["1024"][..., 0] - cases["1024"][..., 1])
        effects[reader] = {group: {name: continuous_interval(delta[..., j, k], families)
                                   for k, name in enumerate(MEASURES)} |
                           {"extra_discarded_mass": continuous_interval(discarded[..., j].mean(axis=2), families)}
                           for j, group in enumerate(GROUPS)}
        for group in GROUPS:
            row = effects[reader][group]
            d = row["dense_reference_mass"]["mean_delta"] + row["extra_discarded_mass"]["mean_delta"]
            assert abs(d - row["dense_reference_mass_kept"]["mean_delta"]) < 1e-8
        support = GROUPS.index("support")
        added = GROUPS.index("added_reference")
        short_support = cases["1024"][..., support, 0]
        long_support = cases["8192"][..., support, 0]
        added_mass = cases["8192"][..., added, 0]
        assert np.all((added_mass >= 0) & (added_mass < 1))
        conditional_support = long_support / (1 - added_mass)
        redistribution = short_support - conditional_support
        dilution = conditional_support * added_mass
        assert np.allclose(redistribution + dilution, short_support - long_support, atol=1e-8)
        conditioning[reader] = {"short_supported_mass": float(short_support.mean()),
            "long_supported_mass": float(long_support.mean()),
            "long_support_conditional_on_original_tokens": float(conditional_support.mean()),
            "mass_drop_within_original_tokens": continuous_interval(redistribution.mean(axis=2), families),
            "mass_drop_from_appended_normalization": continuous_interval(dilution.mean(axis=2), families)}
    return {"protocol": PROTOCOL, "queries": 64, "groups": GROUPS, "measures": MEASURES,
            "readers": outcomes, "one_k_minus_eight_k": effects,
            "conditional_prefix_diagnostic": conditioning, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
