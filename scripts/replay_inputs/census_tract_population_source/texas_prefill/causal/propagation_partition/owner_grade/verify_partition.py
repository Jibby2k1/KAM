"""Authenticate every new blind partition edge against exact previous score words."""

from math import isclose

from reduce_partition import REGIONS, require
import reduce_propagation as prior
import verify_propagation as nativecheck


SHARDS = nativecheck.SHARDS
CORE_FORWARDS, SUPPORT_FORWARDS, HEAD_REPLAYS = 5184, 16, 4
FIDELITY = {"stock_copy": 288, "early_trajectory": 1152, "partition_reads": 3456,
            "prior_stock_equal": 288, "prior_early_equal": 1152, "prior_complement_equal": 1152,
            "support_plain_stock": 4, "support_early_self": 4, "support_late_self": 8, "support_head": 4}
ZERO_KEYS = ("zero_prompt_checks", "zero_bridge_checks")


def partition_words(new, older, preceding_stock, case, literal_width):
    require(nativecheck.exact(new, {"early_geometry", "partition"})
            and nativecheck.exact(new["partition"], {"corners", "late_geometry", "zero_region_exact"}),
            "partition does not preserve the registered literal lane and four-corner form")
    early = nativecheck.geometry(new["early_geometry"], literal_width, early=True)
    measured = new["partition"]
    require(nativecheck.exact(measured["corners"], prior.CORNERS)
            and nativecheck.exact(measured["late_geometry"], REGIONS)
            and nativecheck.exact(measured["zero_region_exact"], REGIONS), "missing one fixed corner or region")
    words = {corner: nativecheck.bf16_words(score) for corner, score in measured["corners"].items()}
    reference = older["sites"][prior.SITES[0]]["corners"]
    require(words["00"] == preceding_stock == nativecheck.bf16_words(reference["00"])
            and words["11"] == nativecheck.bf16_words(reference["01"]),
            "the current stock or colon-held complement failed prior native scalar parity")
    prompt_end = case.late_sites[prior.SITES[1]]+1
    bridge_width = case.late_sites[prior.SITES[0]]-prompt_end
    require(bridge_width == 6 and case.width == prompt_end + bridge_width + 1,
            "prompt and six-token bridge do not partition the colon complement exactly")
    p = nativecheck.geometry(measured["late_geometry"][REGIONS[0]], prompt_end)
    b = nativecheck.geometry(measured["late_geometry"][REGIONS[1]], bridge_width)
    zero_p, zero_b = measured["zero_region_exact"][REGIONS[0]], measured["zero_region_exact"][REGIONS[1]]
    require(zero_p is (p["changed_rows"] == 0) and zero_b is (b["changed_rows"] == 0),
            "exact unchanged-region flags do not agree with the registered displacement audits")
    if zero_p:
        require(words["10"] == words["00"] and words["11"] == words["01"], "zero prompt region failed both exact corner identities")
    if zero_b:
        require(words["01"] == words["00"] and words["11"] == words["10"], "zero bridge region failed both exact corner identities")
    return early, int(zero_p), int(zero_b)


def verify_records(cases, records, previous):
    require(type(records) is list and len(records) == len(cases) == 8, "the exact complete native partition shard is required")
    supported, _ = nativecheck.support(cases)
    admitted, zeros = {}, dict.fromkeys(ZERO_KEYS, 0)
    forwards = target_edges = 0
    for case, record in zip(cases, records, strict=True):
        require(nativecheck.exact(record, {"id", "stock", "edges", "support", "forward_count"})
                and record["id"] == case.id and record["support"] is (case.id in supported)
                and type(record["forward_count"]) is int and record["forward_count"] == (656 if record["support"] else 648)
                and type(record["stock"]) is type(record["edges"]) is list
                and len(record["stock"]) == len(record["edges"]) == 36, "fixed shard count or support identity mismatch")
        reference = previous[case.id]
        stock_words, edges = {}, {}
        for identity, stock in zip(sorted(case.views), record["stock"], strict=True):
            require(nativecheck.exact(stock, {"id", "score"}) and stock["id"] == identity, "stock projection omitted or reordered a view")
            words = nativecheck.bf16_words(stock["score"])
            require(words == nativecheck.bf16_words(reference["stock"][identity]), "exact previously published stock score changed")
            stock_words[identity] = words
        registered = sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id)
        for edge, cell in zip(registered, record["edges"], strict=True):
            require(nativecheck.exact(cell, {"id", "hosts"}) and cell["id"] == edge.id and nativecheck.exact(cell["hosts"], prior.HOSTS),
                    "new study cannot omit a fixed target edge or include the older equal-target control lane")
            old = reference["edges"][edge.id]
            slots = nativecheck.arm_slots(case, edge)
            audit = {}
            for host, identity in zip(prior.HOSTS, (edge.left, edge.right), strict=True):
                arms = cell["hosts"][host]
                require(nativecheck.exact(arms, prior.ARMS), "signed edge must have both fixed literal lanes in each direction")
                audit[host] = {}
                for arm, value in arms.items():
                    width = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in slots[arm])
                    checked, zp, zb = partition_words(value, old[host][arm], stock_words[identity], case, width)
                    audit[host][arm] = checked
                    zeros[ZERO_KEYS[0]] += zp
                    zeros[ZERO_KEYS[1]] += zb
            for arm in prior.ARMS:
                left, right = (audit[host][arm] for host in prior.HOSTS)
                require(left["changed_rows"] == right["changed_rows"]
                        and isclose(left["frobenius"], right["frobenius"], rel_tol=1e-12, abs_tol=1e-12),
                        "literal early lanes do not use the same paired native endpoints")
            target_edges += 1
            edges[edge.id] = cell["hosts"]
        forwards += record["forward_count"]
        admitted[case.id] = {"edges": edges}
    require((forwards, target_edges) == (CORE_FORWARDS + SUPPORT_FORWARDS, 288)
            and all(0 <= number <= 1152 for number in zeros.values()), "completed shard does not match all registered forwards")
    return admitted, FIDELITY | zeros
