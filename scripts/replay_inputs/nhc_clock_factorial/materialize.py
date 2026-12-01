"""Construct a four-arm NOAA clock-format × displayed-record diagnostic from blind views."""

from argparse import ArgumentParser
from collections import Counter
from datetime import timedelta
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ORACLE_PIN = "dd3bbb4d0ae86c4e6761526e431fd1966c06e7560669f5ca61c7f22d98ae3dc8"
INPUT_PINS = {
    "development": "3b432d4de165e9fd167a3d305cfd26f155f4bad761faebeac883fc1416a39d69",
    "test": "795387de978ce53d88572f1dad162c01a3c3671835abc66c97f6b77a28ec92da",
}
PHASE_COUNTS = {"development": (2, 2), "test": (27, 8)}
ARMS = ("full_raw", "full_iso", "target_raw", "target_iso")
PARTS = ("storm_slot", "question", "cutoff", "record_order", "option_order")
QUESTIONS = ("support", "wind_value")
CUTOFFS = ("before", "after")
ROW_FIELDS = set(PARTS) | {"id", "prompt", "alignment"}
EXACT_CUTOFF_LINE = re.compile(r"(?m)^Recorded issue cutoff UTC \(inclusive\): [0-9T:Z-]+$")
META_ISO = re.compile(r"\nRecorded issuer UTC \(ISO\): [0-9T:Z-]+\nForecast valid UTC \(ISO\): [0-9T:Z-]+\Z")


def require(test, error):
    if not test:
        raise ValueError(error)


def digest(payload):
    return sha256(payload).hexdigest()


def checked_bytes(path, expected):
    payload = path.read_bytes()
    require(digest(payload) == expected, "Pin mismatch for " + path.name)
    return payload


def wire(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def put(path, payload):
    with path.open("xb") as file:
        file.write(payload)
    return {"bytes": len(payload), "sha256": digest(payload)}


def load_oracle(path):
    checked_bytes(path, ORACLE_PIN)
    spec = importlib.util.spec_from_file_location("frozen_e142_visible_parser", path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    return oracle


def clock(value):
    return value.strftime("%Y-%m-%dT%H:%MZ")


def annotate(document, record, oracle):
    require(not META_ISO.search(document), "Original document unexpectedly contains normalized clock suffix")
    issuer, valid = clock(record["issue"]), clock(record["valid"])
    require((oracle.query_datetime(issuer), oracle.query_datetime(valid)) ==
            (record["issue"], record["valid"]), "Normalized timestamp lost precision")
    return f"{document}\nRecorded issuer UTC (ISO): {issuer}\nForecast valid UTC (ISO): {valid}"


def prompt_sections(prompt, oracle):
    lead, sep, suffix = prompt.partition(oracle.BANK_HEADER)
    bank, boundary, question = suffix.partition(oracle.QUERY_HEADER)
    require(sep and boundary and lead and question, "Original prompt lost expected framing")
    delimiters = list(oracle.DOC.finditer(bank))
    require(len(delimiters) == 4 and delimiters[0].start() == 0, "Expected exactly four initial record spans")
    documents = []
    for left, right in zip(delimiters, delimiters[1:]):
        raw = bank[left.start():right.start()]
        require(raw.endswith("\n\n"), "Wrong regular document separator")
        documents.append(raw[:-2])
    documents.append(bank[delimiters[-1].start():])
    require("\n\n".join(documents) == bank, "Original bank did not reconstruct exactly")
    return lead + sep, tuple(documents), tuple(x[1] for x in delimiters), boundary + question


def render_view(row, oracle):
    prefix, raw, labels, query = prompt_sections(row["prompt"], oracle)
    records, atcf, valid, cutoff, kind, options = oracle.parsed(row["prompt"])
    require(kind == row["question"] and labels == tuple(record["document"] for record in records),
            "Visible rendering and typed fields disagree")
    hits = tuple(i for i, record in enumerate(records) if record["atcf"] == atcf)
    require(len(hits) == 2 and len({record["atcf"] for record in records}) == 2 and
            all(records[i]["valid"] == valid for i in hits), "Exact key filter did not retain only both co-valid versions")
    typed = sorted((records[i] for i in hits), key=lambda record: record["issue"])
    latest = typed[-1]["issue"]
    require(latest - typed[0]["issue"] == timedelta(hours=12) and
            cutoff == (latest - timedelta(minutes=1) if row["cutoff"] == "before" else latest),
            "Inclusive cutoff is not the immutable matched-pair contrast")
    retained = tuple(raw[i] for i in hits)
    annotated = tuple(annotate(document, record, oracle) for document, record in zip(raw, records, strict=True))
    retained_iso = tuple(annotate(raw[i], records[i], oracle) for i in hits)
    require(retained_iso == tuple(annotated[i] for i in hits), "Record filtering and timestamp formatting failed to commute")
    require(tuple(META_ISO.sub("", text) for text in annotated) == raw and
            tuple(META_ISO.sub("", text) for text in retained_iso) == retained,
            "Clock suffix changed native source text")
    bodies = dict(zip(ARMS, (raw, annotated, retained, retained_iso), strict=True))
    variants = {arm: dict(row, prompt=prefix + "\n\n".join(bodies[arm]) + query) for arm in ARMS}
    require(variants["full_raw"] == row, "Full raw view differs from the frozen original")
    scrubbed, n_cutoff = EXACT_CUTOFF_LINE.subn("Recorded issue cutoff UTC (inclusive): [CUT]", query)
    require(n_cutoff == 1, "Expected one exact use of cutoff control")
    optionless, n_options = oracle.ANSWERS.subn("\nA. [OPTION]\nB. [OPTION]\nAnswer exactly A or B.", query)
    require(n_options == 1, "Expected only the two frozen options")
    exposed = set()
    if kind == "wind_value":
        target_values = {f"{records[i]['wind']} knots" for i in hits}
        require(target_values <= set(options) <= {f"{r['wind']} knots" for r in records},
                "Wind options depart from the E142 contract")
        exposed = target_values
    else:
        require(set(options) == {f"Bulletin {records[i]['document']}" for i in hits},
                "A support alternative was removed")
    return variants, (bodies, query, scrubbed, optionless, options), (
        len(exposed) if kind == "wind_value" else None
    )


def render_panel(pairs, count, blocks, oracle):
    require(len(pairs) == count and len({p["pair_id"] for p in pairs}) == count and
            len({p["block"] for p in pairs}) == blocks, "Fixed panel grouping changed")
    rendered = {arm: [] for arm in ARMS}
    seen = set()
    availability = Counter()
    axes = set(product((0, 1), QUESTIONS, CUTOFFS, (0, 1), (0, 1)))
    for pair in pairs:
        geometry = {}
        require(set(pair) == {"pair_id", "block", "views"} and len(pair["views"]) == 32,
                "Original pair envelope changed")
        current = {arm: dict(pair, views=[]) for arm in ARMS}
        for row in pair["views"]:
            require(set(row) == ROW_FIELDS and row["id"] not in seen and
                    row["alignment"] == (1 if row["option_order"] == 0 else -1),
                    "Opaque geometry or aligned sign changed")
            seen.add(row["id"])
            key = tuple(row[field] for field in PARTS)
            require(key not in geometry, "Duplicated source axis cell")
            variants, geometry[key], visible_amounts = render_view(row, oracle)
            if visible_amounts:
                availability[visible_amounts] += 1
            for arm in ARMS:
                current[arm]["views"].append(variants[arm])
        require(set(geometry) == axes, "Mirror or cutoff axis is incomplete")
        for (slot, question, cutoff, order, option), cell in geometry.items():
            bodies, query, scrubbed, optionless, choices = cell
            cutoff_cell = geometry[slot, question, "after" if cutoff == "before" else "before", order, option]
            order_cell = geometry[slot, question, cutoff, 1 - order, option]
            option_cell = geometry[slot, question, cutoff, order, 1 - option]
            require(bodies == cutoff_cell[0] and query != cutoff_cell[1] and scrubbed == cutoff_cell[2],
                    "Paired prompts changed outside the intended cutoff line")
            require(query == order_cell[1] and all(bodies[arm][::-1] == order_cell[0][arm] for arm in ARMS),
                    "Document mirror is no longer an exact reversal")
            require(bodies == option_cell[0] and optionless == option_cell[3] and choices[::-1] == option_cell[4],
                    "Options are no longer an exact independent mirror")
        for arm in ARMS:
            rendered[arm].append(current[arm])
    require(len(seen) == count * 32 and availability == {1: count * 8, 2: count * 8},
            "Unexpected shift in target-only option availability")
    return rendered, {
        "matched_pairs": count,
        "fixed_blocks": dict(sorted(Counter(o["block"] for o in pairs).items())),
        "views_per_arm": count * 32,
        "oracle_verified_views_per_arm": count * 32,
        "stable_numeric_views_one_option_retained_per_target_arm": availability[1],
        "changed_numeric_views_both_options_retained_per_target_arm": availability[2],
    }


def generated_panel(oracle):
    bank = []
    storms = ("AL912022", "EP912022")
    labels = ("DA0A0A0A0", "DA1A1A1A1", "DB0B0B0B0", "DB1B1B1B1")
    winds = ((35, 45), (55, 55))
    issues = ("2100 UTC FRI DEC 31 2021", "0900 UTC SAT JAN 1 2022")
    for slot, version in product((0, 1), (0, 1)):
        bank.append(
            f"Bulletin {labels[slot * 2 + version]}\nTEST FORECAST/ADVISORY NUMBER {1 + version}\n"
            f"NWS NATIONAL HURRICANE CENTER MIAMI FL  {storms[slot]}\n{issues[version]}\nForecast excerpt\n"
            f"FORECAST VALID 01/1800Z  1.0N 2.0W\nMAX WIND {winds[slot][version]} KT...GUSTS 85 KT."
        )
    orders = ((0, 2, 1, 3), (3, 1, 2, 0))
    iso_cutoffs = ("2022-01-01T08:59Z", "2022-01-01T09:00Z")
    pair = {"pair_id": "synthetic-case", "block": "synthetic", "views": []}
    truth = dict(pair, views=[])
    for slot, kind, version, order, layout in product((0, 1), QUESTIONS, (0, 1), (0, 1), (0, 1)):
        stem = oracle.QTEXT[kind]
        if kind == "support":
            options = tuple(f"Bulletin {label}" for label in labels[slot * 2:slot * 2 + 2])
            canonical = version
        elif slot == 0:
            options = ("35 knots", "45 knots")
            canonical = version
        else:
            options = ("35 knots", "55 knots")
            canonical = 1
        a, b = options[::-1] if layout else options
        record_text = "\n\n".join(bank[i] for i in orders[order])
        prompt = ("Use only the shown archival NHC excerpts. Treat printed forecast valid UTC and recorded bulletin "
                  f"issue UTC as separate clocks.\n\n{oracle.BANK_HEADER}{record_text}{oracle.QUERY_HEADER}"
                  f"Storm ATCF identifier: {storms[slot]}\nForecast valid UTC: 2022-01-01T18:00Z\n"
                  f"Recorded issue cutoff UTC (inclusive): {iso_cutoffs[version]}\n{stem}\n"
                  f"A. {a}\nB. {b}\nAnswer exactly A or B.")
        opaque = "generated-" + str(len(pair["views"]))
        expected = "AB"[canonical ^ layout]
        output = {
            "id": opaque, "source_class": ("changed", "stable")[slot], "correct_sign": 1 - 2 * canonical,
            "expected": expected, "correct_document": labels[slot * 2 + version],
            "correct_wind_kt": winds[slot][version], "eligible_target_versions": 1 + version,
        }
        known = oracle.oracle(prompt)
        require(all(known[key] == output[key] for key in ("expected", "correct_document", "correct_wind_kt",
                                                          "eligible_target_versions")),
                "Generated truth disagrees with the independent visible parser")
        pair["views"].append({"id": opaque, "prompt": prompt, "storm_slot": slot, "question": kind,
                              "cutoff": CUTOFFS[version], "record_order": order, "option_order": layout,
                              "alignment": 1 - 2 * layout})
        truth["views"].append(output)
    arms, metrics = render_panel([pair], 1, 1, oracle)
    require(all("Forecast valid UTC (ISO): 2022-01-01T18:00Z" in row["prompt"] and
                "Recorded issuer UTC (ISO): 2021-12-31T21:00Z" in row["prompt"] and
                "Recorded issuer UTC (ISO): 2022-01-01T09:00Z" in row["prompt"]
                for row in arms["target_iso"][0]["views"]), "Generated year rollover did not survive")
    return arms, [truth], metrics


def run(blind, result, oracle_path):
    require(blind.resolve().name == "blind", "Expected the separate source blind directory")
    lock = json.loads((HERE / "execution-lock.json").read_bytes())
    for path, expected in lock["source_code_sha256"].items():
        checked_bytes(HERE / path, expected)
    require(lock["frozen_before_natural_materialization"] and lock["input_blind_sha256"] == INPUT_PINS and
            lock["oracle_sha256"] == ORACLE_PIN, "Unexpected pre-rendering lock")
    oracle = load_oracle(oracle_path)
    generated, synthetic_truth, metrics = generated_panel(oracle)
    result.mkdir(mode=0o700)
    (result / "blind").mkdir(mode=0o700)
    (result / "generated").mkdir(mode=0o700)
    (result / "generated" / "blind").mkdir(mode=0o700)
    for arm in ARMS:
        (result / "blind" / arm).mkdir(mode=0o700)
    pins = {}
    for arm in ARMS:
        path = f"generated/blind/{arm}.json"
        pins[path] = put(result / path, wire(generated[arm]))
    pins["generated/truth.json"] = put(result / "generated" / "truth.json", wire(synthetic_truth))
    counts = {"generated": metrics}
    for phase, (units, n_blocks) in PHASE_COUNTS.items():
        raw = checked_bytes(blind / f"{phase}.json", INPUT_PINS[phase])
        pairs = json.loads(raw)
        rendered, counts[phase] = render_panel(pairs, units, n_blocks, oracle)
        for arm in ARMS:
            body = wire(rendered[arm])
            require(arm != "full_raw" or body == raw, "Complete original E142 blind file differs in bytes")
            path = f"blind/{arm}/{phase}.json"
            pins[path] = put(result / path, body)

    safe = {
        "protocol_sha256": lock["source_code_sha256"]["PROTOCOL.md"],
        "execution_lock_sha256": digest((HERE / "execution-lock.json").read_bytes()),
        "visible_parser_sha256": ORACLE_PIN,
        "source_blind_sha256": INPUT_PINS, "artifact_commitments": pins, "counts": counts,
        "raw_original_files_byte_identical": True, "condition_factors_commute": True,
        "withheld_natural_truth_opened": False, "model_scored": False,
    }
    print("Count-only factorial admission SHA-256", put(result / "admission.json", wire(safe))["sha256"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--e142-blind", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fixture:
        require(args.e142_blind is None and args.out is None, "Fixture must not touch natural inputs or outputs")
        generated_panel(load_oracle(args.oracle))
        print("Generated four-arm direction, cutoff, ISO year rollover, and mirror fixtures passed.")
    else:
        if args.e142_blind is None or args.out is None:
            parser.error("--e142-blind and --out are required")
        run(args.e142_blind, args.out, args.oracle)
