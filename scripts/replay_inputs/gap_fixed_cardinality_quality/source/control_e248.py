"""Public upstream commitments and independently derived workload accounting."""
from collections import Counter

from common import HERE, checked, digest, key, read, require
from serve_e236 import design_e236


def design_e248():
    cfg, lock209, models, lock236, source = design_e236()
    lock = read(HERE / "SCORE_LOCK_E248.json")
    require(digest(HERE / "SCORE_LOCK_E236.json") == lock["e236_lock_sha256"],
            "upstream E236 lock changed")
    parent = checked(HERE / "inherited-e236-aggregate-json-v2.json", lock["e236_aggregate_sha256"])
    roster = [key(cfg["checkpoints"][n]) for n in lock236["checkpoint_indices"]]
    require(parent["study"] == lock236["study"] and parent["aggregate_only"] is True
            and parent["registered_digest_sha256"] == lock["e236_lock_sha256"]
            and parent["checkpoint_order"] == roster and set(parent["checkpoints"]) == set(roster)
            and parent["source_role_rows"] == lock236["rows"], "incompatible upstream summary")
    for name in roster:
        receipt = parent["checkpoints"][name]
        report = receipt["data"]
        factors = report["factor_outcomes"]
        full_only = factors["full_only_assembly"]["treated_views"]
        require(receipt["status"] == "sealed-complete" and report["tag"] == name
                and report["source_sha256"] == lock236["base_role_source_sha256"]
                and report["complete_baseline_raw_comparison"]["exact_two_column_bitwise_matches"] == lock236["presentations"]
                and full_only["exact_two_column_bitwise_matches"] == lock236["presentations"]
                and factors["padding_width_only"]["treated_views"]["compared"] == 0,
                "upstream original runtime, assembly, or common-width scope did not pass")
    shapes, census, peer_changed = public_counts(source, lock236["original_batch"])
    require(sum(shapes.values()) == parent["original_historical_batch_count"]
            and sum(len_ * n for (_, len_), n in shapes.items()) == lock236["presentations"]
            and sum(row["logical_requests"] for row in census.values()) == lock236["rows"]
            and sum(n for (_, len_), n in shapes.items() if len_ == lock236["original_batch"])
            == parent["expected_full_B8_batches"], "upstream public count mismatch")
    return cfg, lock209, models, lock236, source, lock, shapes, census, peer_changed


def public_counts(source, standard):
    shapes = Counter()
    for width, views in source["width_buckets"].items():
        count, tail = divmod(views, standard)
        if count:
            shapes[int(width), standard] = count
        if tail:
            shapes[int(width), tail] = 1
    census = {}
    changed = 0
    for (width, capacity), batches in shapes.items():
        physical_views = batches * capacity
        require(physical_views % 2 == 0, "shape census cannot contain indivisible logical pairs")
        logical = physical_views // 2
        one_launches = (logical + capacity - 1) // capacity
        one_physical = one_launches * capacity
        if capacity > 1 and batches > 1:
            changed += physical_views
        census[f"{width}/{capacity}"] = {
            "logical_units": one_launches, "logical_requests": logical,
            "one_view": {"physical_batches": one_launches, "physical_views": one_physical,
                         "focal_views": logical, "filler_views": one_physical - logical},
            "mirrored": {"physical_batches": batches, "physical_views": physical_views,
                         "focal_views": physical_views, "filler_views": 0},
        }
    return shapes, census, changed


def shell_counts(shapes):
    return {f"{width}/{rows}": n for (width, rows), n in sorted(shapes.items())}
