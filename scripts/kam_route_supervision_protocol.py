"""Frozen identifiers and comparison constants for the routing diagnostics."""

GRADIENT_PROTOCOL = "kam-route-gradients-v1"
DIRECT_PROTOCOL = "kam-direct-route-supervision-v1"
LAYERS = (8, 16, 24)
ROUTE_WEIGHT = .1
OBJECTIVES = ("endpoint", "endpoint-and-route")

HEAD_BUDGET_PROTOCOL = "kam-head-budget-route-supervision-v1"
HEAD_BUDGET_RECIPES = {
    "all-low": (.01, None),
    "top4-low": (.01, 4),
    "top4-high": (.1, 4),
}

POSITION_HEAD_PROTOCOL = "kam-position-diverse-four-head-training-v1"
POSITION_HEAD_RECIPES = ("top4-high", "top4-low")

FRONTIER_PROTOCOL = "kam-question-route-score-frontier-v1"
FRONTIER_PANELS = ("fit-4k", "native-original-8k", "native-near-8k", "native-near-4k", "2wiki-8k")
FRONTIER_METRICS = ("logmean_margin", "relative_correct", "two_group_loss", "cutoff_margin",
           "reconstructed_correct", "selected_margin", "gold_hit", "rival_hit", "flex_set_parity")
