"""Independent blind tape conformance for all eight A/P/B cube vertices."""

from math import isclose

from reduce_cube import CORNERS, REGIONS, require
import reduce_propagation as prior
import verify_propagation as check


BY_PROPAGATION = {"000": "00", "100": "10", "011": "01", "111": "11"}
BY_PARTITION = {"000": "00", "010": "10", "001": "01", "011": "11"}
CORE_FORWARDS, SUPPORT_FORWARDS, HEAD_REPLAYS = 9792, 16, 4
SHARDS = check.SHARDS
FIDELITY = {"stock_copy": 288, "early_trajectory": 1152, "full_edit_copy": 1152, "cube_reads": 6912,
            "prior_propagation_stock_equal": 288, "prior_partition_stock_equal": 288,
            "prior_propagation_equal": 4608, "prior_partition_equal": 4608, "support_plain_stock": 4,
            "support_early_self": 4, "support_late_self": 8, "support_head": 4}
ZERO_KEYS = tuple(f"zero_{name}_checks" for name in REGIONS)


def widths(case):
    colon = case.late_sites[prior.SITES[0]]
    prompt = case.late_sites[prior.SITES[1]]+1
    require((prompt, colon-prompt, case.width-colon) == (98, 6, 1), "fixed prompt/bridge/colon source regions changed")
    return dict(zip(REGIONS, (1, prompt, colon-prompt), strict=True))


def validate_arm(record, old_propagation, old_partition, stock, region_widths, early_width):
    require(check.exact(record, {"early_geometry", "cube"}), "signed arm no longer has literal geometry and a cube")
    early = check.geometry(record["early_geometry"], early_width, early=True)
    cube = record["cube"]
    require(check.exact(cube, {"corners", "late_geometry", "zero_region_exact"})
            and check.exact(cube["corners"], CORNERS) and check.exact(cube["late_geometry"], REGIONS)
            and check.exact(cube["zero_region_exact"], REGIONS), "missing one registered cube vertex or region")
    scores = {key: check.bf16_words(cube["corners"][key]) for key in CORNERS}
    require(scores["000"] == stock, "cube stock failed native scalar parity")
    for name, joins, before in (("propagation", BY_PROPAGATION, old_propagation["sites"][prior.SITES[0]]["corners"]),
                                ("partition", BY_PARTITION, old_partition["partition"]["corners"])):
        require(all(scores[key] == check.bf16_words(before[vertex]) for key, vertex in joins.items()),
                f"one exact prior {name} anchor failed replay")
    zero = {}
    for position, name in enumerate(REGIONS):
        measured = check.geometry(cube["late_geometry"][name], region_widths[name])
        unchanged = measured["changed_rows"] == 0
        require(cube["zero_region_exact"][name] is unchanged, "zero-region flag disagrees with exact changed-row count")
        if unchanged:
            require(all(scores[key] == scores[key[:position]+"1"+key[position+1:]] for key in CORNERS if key[position] == "0"),
                    f"zero {name} region failed one of its four exact face identities")
        zero[f"zero_{name}_checks"] = int(unchanged)
    return early, zero


def verify_records(cases, rows, colon, partition):
    require(type(rows) is list and len(rows) == len(cases) == 8, "the complete exact eight-county shard is required")
    support, _ = check.support(cases)
    admitted, zeros = {}, dict.fromkeys(ZERO_KEYS, 0)
    forwards = pairs = 0
    for case, row in zip(cases, rows, strict=True):
        require(check.exact(row, {"id", "stock", "edges", "support", "forward_count"}) and row["id"] == case.id
                and row["support"] is (case.id in support) and type(row["forward_count"]) is int
                and row["forward_count"] == 1224+8*row["support"] and type(row["stock"]) is type(row["edges"]) is list
                and len(row["stock"]) == len(row["edges"]) == 36, "fixed cube row count, support or identity changed")
        regions = widths(case)
        before, split = colon[case.id], partition[case.id]
        stock, kept = {}, {}
        for identity, card in zip(sorted(case.views), row["stock"], strict=True):
            require(check.exact(card, {"id", "score"}) and card["id"] == identity, "stock projection missing or reordered")
            words = check.bf16_words(card["score"])
            require(words == check.bf16_words(before["stock"][identity]), "exact prior stock score changed")
            stock[identity] = words
        edges = sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id)
        for edge, item in zip(edges, row["edges"], strict=True):
            require(check.exact(item, {"id", "hosts"}) and item["id"] == edge.id and check.exact(item["hosts"], prior.HOSTS),
                    "expected the exact complete signed-edge roster and both host directions")
            slots = check.arm_slots(case, edge)
            early = {}
            for host, dest in zip(prior.HOSTS, (edge.left, edge.right), strict=True):
                arms = item["hosts"][host]
                require(check.exact(arms, prior.ARMS), "both registered literal source lanes are mandatory")
                early[host] = {}
                for arm in prior.ARMS:
                    width = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in slots[arm])
                    checked, zero = validate_arm(arms[arm], before["edges"][edge.id][host][arm],
                                                 split["edges"][edge.id][host][arm], stock[dest], regions, width)
                    early[host][arm] = checked
                    for key in ZERO_KEYS:
                        zeros[key] += zero[key]
            for arm in prior.ARMS:
                first, second = (early[host][arm] for host in prior.HOSTS)
                require(first["changed_rows"] == second["changed_rows"]
                        and isclose(first["frobenius"], second["frobenius"], rel_tol=1e-12, abs_tol=1e-12),
                        "the two literal source directions no longer share the same unordered BF16 endpoints")
            kept[edge.id] = item["hosts"]
        pairs += len(kept)
        forwards += row["forward_count"]
        admitted[case.id] = {"edges": kept}
    require(forwards == CORE_FORWARDS+SUPPORT_FORWARDS and pairs == 288 and all(0 <= n <= 1152 for n in zeros.values()),
            "one fixed cube shard did not preserve the complete technical census")
    return admitted, FIDELITY | zeros
