"""Paired article-level allocations and inference for the native NQ component cube."""

import math

import numpy as np


FACTORS = ("H", "X", "U")
BOOTSTRAP_SEED = 901251
DRAWS = 20_000
STOCK_TARGET = .10
MATERIAL = .10
SEPARATION = .05
EQUIVALENCE = .05
FITS = (731201, 731211, 731221)
HOSTS = ("removed", "sham")


def require(check, error):
    if not check:
        raise ValueError(error)


def checked_values(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 5 and values.shape[1:] == (len(FITS), 2, 2, 2) and len(values) > 0
            and np.isfinite(values).all() and (values <= 0.).all(),
            "cube scores require one finite nonpositive likelihood per article/fit/host/X/U")
    return values


def raw_contrasts(values):
    """Frame effects in the fixed 0=removed to 1=sham direction."""
    y = checked_values(values)
    total = y[:, :, 1, 1, 1] - y[:, :, 0, 0, 0]
    factor_edges = {}
    allocation = {}
    for axis, factor in enumerate(FACTORS, start=2):
        moved = np.moveaxis(y, axis, -1)
        edges = moved[..., 1] - moved[..., 0]
        factor_edges[factor] = edges
        allocation[factor] = (2. * edges[:, :, 0, 0] + edges[:, :, 1, 0]
                              + edges[:, :, 0, 1] + 2. * edges[:, :, 1, 1]) / 6.
    interaction = y[:, :, :, 1, 1] - y[:, :, :, 1, 0] - y[:, :, :, 0, 1] + y[:, :, :, 0, 0]
    whole_by_host = y[:, :, :, 1, 1] - y[:, :, :, 0, 0]
    acquisition = {"X": y[:, :, 0, 1, 0] - y[:, :, 0, 0, 0],
                   "U": y[:, :, 0, 0, 1] - y[:, :, 0, 0, 0],
                   "whole": y[:, :, 0, 1, 1] - y[:, :, 0, 0, 0]}
    lost = {"X": y[:, :, 1, 1, 1] - y[:, :, 1, 0, 1],
            "U": y[:, :, 1, 1, 1] - y[:, :, 1, 1, 0],
            "whole": y[:, :, 1, 1, 1] - y[:, :, 1, 0, 0]}
    endpoints = {}
    for kind, a in acquisition.items():
        loss = lost[kind]
        endpoints[kind] = {"acquisition": a, "loss": loss, "signed_transport": (a + loss) / 2.,
                           "world_neutral_drift": (a - loss) / 2.}
    error = np.abs(allocation["H"] + allocation["X"] + allocation["U"] - total)
    # Preserve the actual allocation rather than redistributing roundoff.
    scale = np.maximum(1., np.max(np.abs(y), axis=(2, 3, 4)))
    require(np.isfinite(error).all() and (error <= 64. * np.finfo(np.float64).eps * scale).all(),
            "Shapley allocation did not reproduce the stock response")
    return {"stock": total, "allocation": {**allocation, "X_minus_U": allocation["X"] - allocation["U"]},
            "edges": factor_edges, "interaction": interaction, "whole_by_host": whole_by_host,
            "endpoints": endpoints, "maximum_allocation_closure_error": float(error.max())}


def article_draws(articles):
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, articles, (DRAWS, articles), dtype=np.int64)


def bootstrap_matrix(values, draws):
    require(values.ndim == 2 and draws.shape == (DRAWS, len(values)) and np.isfinite(values).all(),
            "bootstrap columns must preserve every whole-article block")
    # Use one integer selection tape for all edges/worlds and all fit-averaged columns.
    batches = [values[:, start:start + 8][draws].mean(axis=1) for start in range(0, values.shape[1], 8)]
    return np.concatenate(batches, axis=1)


def summarize_views(matrix, draws):
    keys = list(matrix)
    values = np.stack([matrix[key].mean(axis=1) for key in keys], axis=1)
    points = values.mean(axis=0)
    samples = bootstrap_matrix(values, draws)
    bounds = np.quantile(samples, [.025, .975], axis=0).T
    require(np.isfinite(samples).all(), "nonfinite article bootstrap")
    output = {}
    for i, key in enumerate(keys):
        output[key] = {"mean": float(points[i]), "pointwise_ci95": bounds[i].tolist(),
                       "by_fit": dict(zip(map(str, FITS), matrix[key].mean(axis=0).tolist(), strict=True))}
    return output, samples


def descriptive_measures(values, derived, draws):
    columns = {"stock": derived["stock"], **derived["allocation"]}
    for h, host in enumerate(HOSTS):
        for a, x_world in enumerate(HOSTS):
            for b, u_world in enumerate(HOSTS):
                columns[f"value:{host}:{x_world}:{u_world}"] = values[:, :, h, a, b]
        for other, setting in enumerate(HOSTS):
            columns[f"x:{host}:{setting}"] = derived["edges"]["X"][:, :, h, other]
            columns[f"u:{host}:{setting}"] = derived["edges"]["U"][:, :, h, other]
        columns[f"interaction:{host}"] = derived["interaction"][:, :, h]
        columns[f"whole:{host}"] = derived["whole_by_host"][:, :, h]
    columns["interaction_difference"] = derived["interaction"][:, :, 1] - derived["interaction"][:, :, 0]
    for component, rows in derived["endpoints"].items():
        for name, value in rows.items():
            columns[f"endpoint:{component}:{name}"] = value
    for a, x_world in enumerate(HOSTS):
        for b, u_world in enumerate(HOSTS):
            columns[f"h:{x_world}:{u_world}"] = derived["edges"]["H"][:, :, a, b]
    estimates, _ = summarize_views(columns, draws)
    return {"stock": estimates["stock"],
            "allocation": {name: estimates[name] for name in (*FACTORS, "X_minus_U")},
            "cube_cell_means": {host: {x: {u: estimates[f"value:{host}:{x}:{u}"] for u in HOSTS}
                                      for x in HOSTS} for host in HOSTS},
            "raw_edges": {"by_host": {host: {"X_at_U": {u: estimates[f"x:{host}:{u}"] for u in HOSTS},
                                            "U_at_X": {x: estimates[f"u:{host}:{x}"] for x in HOSTS}} for host in HOSTS},
                          "H_at_X_and_U": {x: {u: estimates[f"h:{x}:{u}"] for u in HOSTS} for x in HOSTS}},
            "host_interaction": {**{host: estimates[f"interaction:{host}"] for host in HOSTS},
                                 "sham_minus_removed": estimates["interaction_difference"]},
            "whole_row_transport_by_host": {host: estimates[f"whole:{host}"] for host in HOSTS},
            "endpoint_transport": {component: {name: estimates[f"endpoint:{component}:{name}"] for name in fields}
                                   for component, fields in derived["endpoints"].items()},
            "maximum_allocation_closure_error": derived["maximum_allocation_closure_error"]}


def simultaneous_primary(derived, draws):
    family = ("X", "U", "X_minus_U")
    columns = {name: derived["allocation"][name] for name in family}
    estimates, samples = summarize_views(columns, draws)
    point = np.asarray([estimates[name]["mean"] for name in family], dtype=np.float64)
    radius = float(np.quantile(np.max(np.abs(samples - point), axis=1), .95))
    return {"method": "unstudentized_max_abs_centered_whole_article_bootstrap", "family": list(family),
            "simultaneous_radius": radius, "estimates": {
                name: {"mean": estimates[name]["mean"], "by_fit": estimates[name]["by_fit"],
                       "simultaneous_ci95": [float(point[i] - radius), float(point[i] + radius)]}
                for i, name in enumerate(family)}}


def decision(stock, simultaneous):
    """Do not infer equivalence from a null or non-dominance decision."""
    stock_ok = (stock["mean"] >= STOCK_TARGET and stock["pointwise_ci95"][0] > 0.
                and all(value > 0. for value in stock["by_fit"].values()))
    primary = simultaneous["estimates"]
    material = {name: (stock_ok and primary[name]["mean"] >= MATERIAL and primary[name]["simultaneous_ci95"][0] > 0.
                       and all(value > 0. for value in primary[name]["by_fit"].values())) for name in ("X", "U")}
    equivalent = {name: (stock_ok and -EQUIVALENCE < primary[name]["simultaneous_ci95"][0]
                         and primary[name]["simultaneous_ci95"][1] < EQUIVALENCE) for name in ("X", "U")}
    difference = primary["X_minus_U"]
    dominance_x = material["X"] and difference["simultaneous_ci95"][0] > SEPARATION and all(
        amount > 0. for amount in difference["by_fit"].values())
    dominance_u = material["U"] and difference["simultaneous_ci95"][1] < -SEPARATION and all(
        amount < 0. for amount in difference["by_fit"].values())
    require(not (dominance_x and dominance_u), "contradictory simultaneous dominance checks")
    branch = {name: "material" if material[name] else "practically_equivalent_to_zero" if equivalent[name] else "unresolved"
              for name in ("X", "U")}
    return {"stock_gate_passed": stock_ok, "stock_target": STOCK_TARGET, "material_threshold": MATERIAL,
            "dominance_separation": SEPARATION, "zero_equivalence_halfwidth": EQUIVALENCE, "branch_decisions": branch,
            "both_material": all(material.values()), "dominance": "X" if dominance_x else "U" if dominance_u else "unresolved",
            "material_branch_confirmation_candidates": [name for name, passing in material.items() if passing],
            "fresh_confirmation_review_eligible": stock_ok and any(material.values())}


def analyze(measures):
    require(set(measures) == {"mean", "first", "summed"}, "all teacher-forced score measures are needed")
    values = {name: checked_values(array) for name, array in measures.items()}
    shapes = {value.shape for value in values.values()}
    require(len(shapes) == 1, "score measures have different article inventories")
    draws = article_draws(len(values["mean"]))
    results, primary = {}, None
    for name, measure in values.items():
        derived = raw_contrasts(measure)
        results[name] = descriptive_measures(measure, derived, draws)
        if name == "mean":
            primary = simultaneous_primary(derived, draws)
    require(primary is not None and math.isfinite(primary["simultaneous_radius"]), "invalid primary allocation radius")
    return {"bootstrap": {"unit": "whole_article", "draws": DRAWS, "seed": BOOTSTRAP_SEED, "generator": "PCG64"},
            "units": {"mean": "nats_per_answer_token", "first": "nats_first_answer_token", "summed": "nats_answer"},
            "measures": results, "primary": primary, "decision": decision(results["mean"]["stock"], primary)}
