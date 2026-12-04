"""Execute one in-memory Natural Questions X/U source-bank case."""
from dataclasses import asdict, replace

import torch

from cube_hooks import CORNERS, HOST_CORNERS
from review_stock import same_tree
from run_source_span import Case
from run_upstream_stock import HIDDEN, SITE_INDEX, NativeLikelihood, answer_likelihood
from source_components import SourceComponentExchange, matching_words, recombine_worlds, represented_add
from span_exchange import HOSTS, SETS, SpanExchange, dose_geometry, require, same_words, select_rows


WORLD_FOR_CORNER = dict(zip("RS", HOSTS, strict=True))
OPPOSITE = dict(zip(HOSTS, reversed(HOSTS), strict=True))
ORDER = tuple((group, host, corner) for group in SETS for host in HOSTS for corner in CORNERS
              if corner != HOST_CORNERS[host])
BASE_FORWARDS = 24
CANARY_EXTRA_FORWARDS = 6


def _positive_list(values):
    return type(values) is list and all(type(word) is int and word >= 0 for word in values)


def _valid_summary(record):
    return (type(record) is dict and set(record) == {"mean", "first", "summed"}
            and all(type(value) is float and -float("inf") < value <= 0 for value in record.values()))


def _check_case(case, ordinal, prior, engineering, canary):
    require(isinstance(case, Case) and type(ordinal) is int and ordinal >= 0
            and type(engineering) is bool and type(canary) is bool and (engineering or not canary),
            "one owner-admitted case and a valid engineering/canary role are required")
    row = case.row
    require(type(row) is dict and set(row) == {"id", "prompt_width", "receiver", "views", "target"}
            and type(row["id"]) is str and bool(row["id"])
            and type(row["prompt_width"]) is int and type(row["receiver"]) is int
            and case.positions.before == row["receiver"] < row["prompt_width"]
            and len(case.positions.witness) == len(case.positions.control)
            and type(row["views"]) is dict and set(row["views"]) == {"intact", *HOSTS}
            and all(_positive_list(view) and len(view) == row["prompt_width"] for view in row["views"].values())
            and _positive_list(row["target"]) and bool(row["target"]), "case source, matched widths or answer geometry differs")
    low, high = (row["views"][host] for host in HOSTS)
    union = set(case.positions.union)
    require(low != high and all(x == y or i in union for i, (x, y) in enumerate(zip(low, high, strict=True))),
            "the two hosts differ outside the frozen source union")
    if engineering:
        require(prior is None, "the original engineering role releases no prior per-case score record")
        return
    require(type(prior) is dict and set(prior) == {"id", "stock", "cuts"} and prior["id"] == row["id"]
            and type(prior["stock"]) is dict and set(prior["stock"]) == set(HOSTS)
            and all(_valid_summary(record) for record in prior["stock"].values())
            and type(prior["cuts"]) is dict and set(prior["cuts"]) == {"embedding", "post_block16"},
            "confirmation requires the exact prior source-span record for this article")
    for host in HOSTS:
        for cut in ("embedding", "post_block16"):
            bank = prior["cuts"][cut]
            require(type(bank) is dict and set(bank) == set(HOSTS) and type(bank[host]) is dict
                    and set(bank[host]) == set(SETS), "the prior source-span host/group grid is incomplete")
            for group in SETS:
                cell = bank[host][group]
                require(type(cell) is dict and "score" in cell and _valid_summary(cell["score"]),
                        "the prior source-span score summary is malformed")
        require(same_tree(prior["cuts"]["embedding"][host]["union"]["score"], prior["stock"][OPPOSITE[host]]),
                "the prior source-span embedding union does not agree with opposite stock")


def _on_cpu(bank):
    return replace(bank, **{name: getattr(bank, name).to(device="cpu") for name in ("incoming", "up", "outgoing")})


def _rms(value, rows):
    return float(torch.linalg.vector_norm(value.double()).item()) / rows ** .5


def _plan(stock, positions):
    """Construct all source words before edited forwards, exactly in CPU and native precision."""
    cpu = {host: _on_cpu(bank) for host, bank in stock.items()}
    cpu_corners, native_corners = recombine_worlds(cpu), recombine_worlds(stock)
    require(all(same_words(cpu_corners[key], native_corners[key].cpu()) for key in CORNERS),
            "preflight CPU and native BF16 cast/add do not represent the same crossed donor words")
    groups, geometry = {}, {}
    for group in SETS:
        _, local = positions.within(group)
        chosen = {}
        for corner in CORNERS:
            x, u = (cpu[WORLD_FOR_CORNER[key]] for key in corner)
            arranged = represented_add(select_rows(x.incoming, local), select_rows(u.up, local))
            require(same_words(arranged, select_rows(cpu_corners[corner], local)),
                    "a direct group recombination disagrees with its selected union words")
            chosen[corner] = arranged
        groups[group] = chosen
        mixed = chosen["SS"].double() - chosen["SR"].double() - chosen["RS"].double() + chosen["RR"].double()
        x_old, x_new = (select_rows(cpu[host].incoming, local).double() for host in HOSTS)
        u_old, u_new = (select_rows(cpu[host].up, local).to(cpu[host].incoming.dtype).double() for host in HOSTS)
        x_norm = float(torch.linalg.vector_norm(x_new - x_old))
        u_norm = float(torch.linalg.vector_norm(u_new - u_old))
        z_norm = float(torch.linalg.vector_norm(chosen["SS"].double() - chosen["RR"].double()))
        current = {"rows": len(local), "mixed_represented_add_frobenius": float(torch.linalg.vector_norm(mixed)),
                   "x_donor_frobenius": x_norm, "cast_u_donor_frobenius": u_norm, "native_z_donor_frobenius": z_norm,
                   "native_z_over_sum_x_u_norms": z_norm / (x_norm + u_norm) if x_norm or u_norm else None, "hosts": {}}
        for host in HOSTS:
            host_corner = HOST_CORNERS[host]
            data = {}
            for corner in CORNERS:
                dose = dose_geometry(chosen[host_corner], chosen[corner])
                data[corner] = {**dose, "rms_row_l2": _rms(chosen[corner].double() - chosen[host_corner].double(), len(local))}
            current["hosts"][host] = data
        geometry[group] = current
    for corner in CORNERS:
        reconstructed = torch.empty_like(groups["union"][corner])
        for group in ("W", "C"):
            _, local = positions.within(group)
            reconstructed.index_copy_(1, torch.tensor(local, dtype=torch.int64), groups[group][corner])
        require(same_words(reconstructed, groups["union"][corner]), "disjoint W and C do not reconstruct the exact planned union")
    return groups, geometry


@torch.inference_mode()
def run_case(case, ordinal, *, embedding, adapter, hidden, score, prior, engineering=False, canary=False):
    """Run one frozen per-case schedule; custody, role gating and publishing belong to the caller.

    `score(prompt_ids, target_ids)` invokes the ordinary unpadded native forward
    and returns `NativeLikelihood`. `prior` is the old confirmation record;
    engineering role runs have no archived per-case reference and pass `None`.
    """
    _check_case(case, ordinal, prior, engineering, canary)
    row, width = case.row, case.width
    spans = SpanExchange(embedding, adapter, case.positions, hidden)
    exchange = SourceComponentExchange(adapter, case.positions, hidden)
    forwards = 0

    def observe(host, target=None):
        nonlocal forwards
        chosen = row["target"] if target is None else target
        value = score(row["views"][host].copy(), chosen.copy())
        forwards += 1
        require(isinstance(value, NativeLikelihood) and value.words.shape == (len(chosen),)
                and value.words.dtype == torch.float32 and bool(torch.isfinite(value.words).all())
                and bool((value.words <= 0).all()), "native likelihood must be finite aligned FP32 answer log probabilities")
        return value

    def passive(host, target=None, keep_embedding=True):
        turns = width if target is None else row["prompt_width"] + len(target) - 1
        # SpanExchange captures the ordinary adapter output just before the
        # same unedited output is verified by the component observer.
        with spans.installed(turns, keep_embedding=keep_embedding), exchange.installed(turns):
            likelihood = observe(host, target)
        bank = exchange.last
        require(same_words(spans.banks["post_block16"].rows, bank.outgoing),
                "independent native span and component captures disagree at block 16")
        return likelihood, bank, spans.banks["embedding"]

    def component_edit(host, group, corner, stock, planned):
        x_donor, u_donor = (stock[WORLD_FOR_CORNER[key]] for key in corner)
        with exchange.installed(width, group=group, reference=stock[host], x_donor=x_donor, u_donor=u_donor):
            likelihood = observe(host)
        require(same_words(exchange.issued_rows.cpu(), planned[group][corner])
                and matching_words(stock[host], exchange.last), "issued source bank or unchanged true-host words differ from preflight")
        return likelihood, exchange.audit

    stocks, banks, embedding_banks = {}, {}, {}
    for host in HOSTS:
        stocks[host], banks[host], embedding_banks[host] = passive(host)
        if prior is not None:
            require(same_tree(stocks[host].summaries(), prior["stock"][host]),
                    "passive stock summary differs from the archived original span forward")
    planned, geometry = _plan(banks, case.positions)
    if canary:
        for host in HOSTS:
            plain = observe(host)
            require(same_words(plain.words, stocks[host].words), "unhooked and passive likelihood words differ")
            actual = row["target"] if len(row["target"]) > 1 else row["target"] * 2
            alternate = [(1 if token == 0 else 0) for token in actual[:-1]] + actual[-1:]
            _, before_a, embed_a = passive(host, target=actual, keep_embedding=False)
            _, before_b, embed_b = passive(host, target=alternate, keep_embedding=False)
            require(matching_words(before_a, before_b) and embed_a.layout == embed_b.layout and same_words(embed_a.rows, embed_b.rows),
                    "a same-width future answer edit changed the earlier embedding or native source component banks")
    for host in HOSTS:
        self_swap, audit = component_edit(host, "union", HOST_CORNERS[host], banks, planned)
        require(audit.self_replay_exact and audit.changed_outgoing_rows == 0 and same_words(self_swap.words, stocks[host].words),
                "an actual post-block union self-copy differed from native stock words")
        donor = OPPOSITE[host]
        with spans.installed(width, cut="embedding", group="union", host=embedding_banks[host], donor=embedding_banks[donor]):
            union = observe(host)
        require(same_words(union.words, stocks[donor].words), "embedding union did not reproduce exact opposite-host likelihood words")
        if prior is not None:
            require(same_tree(union.summaries(), prior["cuts"]["embedding"][host]["union"]["score"]),
                    "embedding union summary differs from the archived original span forward")
    # Full unpadded embeddings are needed only for the two exact controls.
    del embedding_banks
    summaries = {host: stocks[host].summaries() for host in HOSTS}
    outputs = {group: {host: {HOST_CORNERS[host]: summaries[host]} for host in HOSTS} for group in SETS}
    offset = ordinal % len(ORDER)
    for group, host, corner in ORDER[offset:] + ORDER[:offset]:
        value, audit = component_edit(host, group, corner, banks, planned)
        issued_geometry = geometry[group]["hosts"][host][corner]
        require(audit.rows == issued_geometry["row_count"] and audit.changed_outgoing_rows == issued_geometry["changed_rows"],
                "native issued displacement disagrees with predeclared represented geometry")
        issued_geometry["edit_audit"] = asdict(audit)
        score_summary = value.summaries()
        if prior is not None and corner == HOST_CORNERS[OPPOSITE[host]]:
            require(same_tree(score_summary, prior["cuts"]["post_block16"][host][group]["score"]),
                    "a whole post-block donor summary differs from the archived original span forward")
        outputs[group][host][corner] = score_summary
    expected_forwards = BASE_FORWARDS + CANARY_EXTRA_FORWARDS * canary
    require(forwards == expected_forwards and all(set(cells) == set(CORNERS) for groups in outputs.values() for cells in groups.values()),
            "incomplete registered component schedule")
    return {"id": row["id"], "stock": summaries,
            "source_components": {group: {host: {corner: outputs[group][host][corner] for corner in CORNERS}
                                          for host in HOSTS} for group in SETS},
            "geometry": geometry,
            "controls": {"native_forwards": forwards, "edited_component_forwards": len(ORDER),
                         "same_source_diagonals_bitwise": True, "disjoint_group_union_words_exact": True,
                         "cpu_native_crossed_words_exact": True, "post_block_union_self_word_checks": 2,
                         "embedding_union_opposite_word_checks": 2, "archived_stock_summary_checks": 2 if prior else 0,
                         "archived_full_post_block_summary_checks": 6 if prior else 0,
                         "archived_embedding_union_summary_checks": 2 if prior else 0,
                         "unhooked_likelihood_word_checks": 2 if canary else 0, "same_width_future_bank_checks": 2 if canary else 0}}


def native_case(model, stack, mixed, case, ordinal, prior, *, engineering=False, canary=False, device="cuda", hidden=HIDDEN):
    """Bind the existing native score callback and registered post-block-16 module."""
    return run_case(case, ordinal, embedding=model.model.embed_tokens, adapter=stack.modules[SITE_INDEX], hidden=hidden,
                    score=lambda prompt, target: answer_likelihood(model, stack, prompt, target, mixed, device=device),
                    prior=prior, engineering=engineering, canary=canary)
