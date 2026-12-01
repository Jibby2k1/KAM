#!/usr/bin/env python3
"""Development-only dense and hybrid retrieval with sealed ranking and scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import inspect
import os
from pathlib import Path
import platform
from textwrap import dedent
from time import perf_counter_ns

import numpy as np


ROOT = Path(__file__).resolve().parent
BODY = ROOT.parent / "debian_development_body_lexical_scout"
E040 = ROOT.parent / "debian_development_lexical_scout"
LOCK = ROOT / "run-lock.json"
PRIVATE = ROOT / "restricted"
DEPTHS = (16, 32, 64, 128)
ARMS = ("lexical", "dense", "hybrid")
N = 163
MODEL = "sentence-transformers/gtr-t5-base"
REVISION = "9801579ce813fb37541e6098dffd17959fffcd6e"
WEIGHTS = "09fb3d444f67e758ee202396e36971d94d6da970f0283fd21b9c1348f361bcb4"
E040_SOURCE = "02b3e9ee35b7ebd38ad25a325cdb69a71f777d015af31dc457dfbdcc58ce8815"
BODY_PINS = {
    "aggregate-receipt.json":"f0e7ca33938d6c0c0bc07c5610fc948edcc2638b0c650bdaef76d736889502ba",
    "rank-seal.json":"51270045b1e513407a946afc6b4184e3058b6eb8c59a5502b024bdb338751647",
    "run-lock.json":"1a5ee22af8d0d0becf8983225e709093933e6501b7a8727d63aacf7d071beb25",
}


def load_lexical(source):
    spec = importlib.util.spec_from_file_location("lexical_e040", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_ranker(lexical):
    # Expose the full already-computed BM25+trigram ordering without changing its formula.
    definition = dedent(inspect.getsource(lexical.Index.retrieve))
    original = '    orders = (np.argsort(-rrf, kind="stable")'
    assert definition.count(original) == 1
    head = definition[:definition.index(original)]
    source = head + '    return np.argsort(-rrf, kind="stable")\n'
    context = dict(vars(lexical))
    exec(compile(source, "e040-full-reciprocal-rank-order", "exec"), context)
    return context["retrieve"]


def rank_rrf(lexical_ranks, dense_ranks):
    assert lexical_ranks.shape == dense_ranks.shape and lexical_ranks.ndim == 1
    n = len(lexical_ranks)
    points = 1 / (60 + np.arange(1, n+1, dtype=np.float64))
    scores = np.empty(n, dtype=np.float64)
    scores[lexical_ranks] = points
    scores[dense_ranks] += points
    return np.argsort(-scores, kind="stable")


def content_map(banks):
    texts, mappings = {}, []
    for bank in banks:
        ids, keys = [], []
        for cid, profiles in bank["profiles"].items():
            assert profiles and 0 < len(profiles[0]) <= 128
            text = " ".join(profiles[0])
            key = sha256(text.encode("utf-8")).hexdigest()
            assert texts.setdefault(key, text) == text
            ids.append(cid)
            keys.append(key)
        assert ids == sorted(ids)
        mappings.append((ids, keys))
    return texts, mappings


def fixture(lexical):
    profiles = {f"{i:064x}": [[f"term{i}", "synthetic", "candidate"]] for i in range(132)}
    profiles[f"{1:064x}"] = profiles[f"{0:064x}"]
    banks = [{"ordinal": 0, "profiles": profiles}, {"ordinal": 1, "profiles": profiles}]
    texts, mappings = content_map(banks)
    assert len(texts) == 131 and mappings[0][1] == mappings[1][1]
    idx = lexical.Index(profiles)
    top = full_ranker(lexical)(idx, ["term0", "synthetic", "candidate"])
    e040 = idx.retrieve(["term0", "synthetic", "candidate"])["bm25_trigram_rrf"]
    assert [idx.ids[i] for i in top[:128]] == e040 and list(top[:2]) == [0, 1]
    a, b = np.arange(132), np.arange(131, -1, -1)
    f = rank_rrf(a, b)
    expected = np.asarray(sorted(a, key=lambda i: (-(1/(61+i) + 1/(192-i)), i)))
    assert np.array_equal(f, expected)
    assert np.array_equal(rank_rrf(a, a), a)
    first, second = np.asarray([.5,.5,.2]), np.asarray([.2,.5,.5])
    assert list(np.argsort(-first, kind="stable")) == [0,1,2]
    assert list(np.argsort(-second, kind="stable")) == [1,2,0]


def verify_assets(lexical, home):
    assets = lexical.read(home / "assets.json")
    assert assets["model"] == MODEL and assets["revision"] == REVISION
    assert assets["files"]["model.safetensors"] == {"bytes":219268776,"sha256":WEIGHTS}
    assert set(assets["files"]) == {"1_Pooling/config.json","config.json","model.safetensors","modules.json",
                                    "sentence_bert_config.json","special_tokens_map.json","spiece.model",
                                    "tokenizer.json","tokenizer_config.json"}
    for name, pin in assets["files"].items():
        path = home / "model" / name
        assert path.stat().st_size == pin["bytes"] and lexical.digest(path) == pin["sha256"]
    pooling = lexical.read(home / "model/1_Pooling/config.json")
    assert pooling["pooling_mode_mean_tokens"] and pooling["word_embedding_dimension"] == 768
    assert not any(value for key,value in pooling.items() if key.startswith("pooling_mode_") and key != "pooling_mode_mean_tokens")
    assert lexical.read(home / "model/sentence_bert_config.json")["max_seq_length"] == 512
    assert lexical.read(home / "model/config.json")["architectures"] == ["T5EncoderModel"]
    return assets


def prep_body_receipt(lexical):
    for name, sig in BODY_PINS.items():
        assert lexical.digest(BODY / name) == sig
    seal = lexical.read(BODY / "rank-seal.json")
    path = BODY / "preparation-receipt.json"
    assert lexical.digest(path) == seal["preparation_sha256"]
    return lexical.read(path)


def freeze(lexical, assets_root, device):
    import torch
    import transformers

    assert not LOCK.exists() and not PRIVATE.exists()
    assert lexical.digest(E040 / "scout.py") == E040_SOURCE
    body_prep = prep_body_receipt(lexical)
    assets = verify_assets(lexical, assets_root)
    lock = {
        "protocol": "kam-ld06-debian-published-body-dense-hybrid-scout-v1",
        "scope": "Same 163 body and verbatim development cases at two original as-of cutoffs. Retrieval only.",
        "source_preparation_sha256": lexical.digest(BODY / "preparation-receipt.json"),
        "source_bank_sha256": body_prep["e040_bank_projection_sha256"],
        "upstream_body_pins": BODY_PINS, "lexical_source_sha256": E040_SOURCE,
        "prepared_blind_files_sha256": {name: body_prep["private_projection_sha256"][name] for name in ("banks.json.gz","blind-queries.json.gz")},
        "encoder": assets, "assets_manifest_sha256": lexical.digest(assets_root / "assets.json"),
        "encoder_contract": "Original Google GTR-Base T5 encoder, safetensors only, offline, no remote code or prefixes, 512 maximum native tokens without truncation, masked mean and L2 normalization, FP32 including bank and scores, no TF32.",
        "duplicate_cache": "SHA-256 UTF-8 of space-joined same E040 normalized synopsis. Byte equality checked on every digest reuse. Cache only in process, deduplicated across both full banks.",
        "ranking": {"methods":list(ARMS), "depths":list(DEPTHS), "hybrid":"equal full lexical+dense ordinal reciprocal ranks with 60 offset, float64 sum. Stable ties use fixed opaque ID order.",
                    "comparison":"Use E040 primary lexical BM25/trigram; require all new lexical top-128 records exactly match the seal for all prompts. Include the sealed original Dice counts as a separate historical control."},
        "runtime": {"device":device, "python":platform.python_version(), "numpy":np.__version__,"torch":torch.__version__,"transformers":transformers.__version__,
                    "candidate_batch":128,"accuracy_query_batch":64,"timing_batch":[1,64],"warmups":2,"repetitions":5},
        "timing_contract": "Model load, candidate text prep, cold encoding, rematerialization, lexical index, first request, and steady-state timed separately. Warm body-only calls include live tokenizer and encoding for dense/hybrid, cached banks, sort, output IDs; explicit sync before and after each run. Matched batch order across arms, rotates arm order, no warm query-feature cache.",
        "script_sha256": lexical.digest(Path(__file__)),
    }
    lexical.write_new(LOCK, lock)


def check(lexical):
    lock = lexical.read(LOCK)
    assert lock["script_sha256"] == lexical.digest(Path(__file__))
    return lock


def prepare(lexical):
    lock = check(lexical)
    prep = prep_body_receipt(lexical)
    assert lexical.digest(BODY / "preparation-receipt.json") == lock["source_preparation_sha256"]
    PRIVATE.mkdir(mode=0o700)
    for name, pin in lock["prepared_blind_files_sha256"].items():
        source = BODY / "restricted" / name
        raw = source.read_bytes()
        assert sha256(raw).hexdigest() == pin == prep["private_projection_sha256"][name]
        with (PRIVATE / name).open("xb") as out:
            out.write(raw)


class GTR:
    def __init__(self, root, device):
        import torch
        import transformers

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.torch = torch
        self.device = device
        if device == "mps":
            assert torch.backends.mps.is_available()
            assert os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0") == "0"
        if device == "cuda":
            assert torch.cuda.get_device_name() == "NVIDIA L4"
        self.codec = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        self.net = transformers.T5EncoderModel.from_pretrained(root, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32)
        self.net.to(device).eval().requires_grad_(False)
        assert all(p.dtype == torch.float32 and not p.requires_grad for p in self.net.parameters())

    def sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def encode(self, texts):
        torch = self.torch
        with torch.inference_mode():
            batch = self.codec(list(texts), padding=True, truncation=False, return_tensors="pt")
            assert 0 < batch.input_ids.shape[1] <= 512
            batch = batch.to(self.device)
            out = self.net(**batch).last_hidden_state
            pooled = (out * batch.attention_mask.unsqueeze(-1)).sum(1)
            return torch.nn.functional.normalize(pooled, dim=-1)


def measured(encoder, func):
    if encoder:
        encoder.sync()
    start = perf_counter_ns()
    value = func()
    if encoder:
        encoder.sync()
    return value, (perf_counter_ns() - start)/1e6


def candidate_cache(gtr, texts, mappings, batch):
    torch = gtr.torch
    keys = sorted(texts, key=lambda key: (len(texts[key].split()), key))
    chunks = [gtr.encode([texts[key] for key in keys[i:i+batch]]) for i in range(0,len(keys),batch)]
    pooled = torch.cat(chunks)
    assert tuple(pooled.shape) == (len(keys), 768)
    assert bool(torch.isfinite(pooled).all().cpu())
    rows = {key:i for i,key in enumerate(keys)}
    return pooled, rows


class Search:
    def __init__(self, gtr, ids, vectors, index, lexical_order):
        self.gtr, self.ids, self.vectors, self.index, self.lexical_order = gtr, ids, vectors, index, lexical_order
        assert ids == index.ids and vectors.shape == (len(ids),768)

    def dense_orders(self, queries):
        torch = self.gtr.torch
        q = self.gtr.encode([" ".join(words) for words in queries])
        with torch.inference_mode():
            scores = (q @ self.vectors.T).cpu().numpy()
        assert np.isfinite(scores).all()
        return np.argsort(-scores, axis=1, kind="stable")

    def search(self, queries, methods):
        lexical = [self.lexical_order(self.index, words) for words in queries] if "lexical" in methods or "hybrid" in methods else None
        dense = self.dense_orders(queries) if "dense" in methods or "hybrid" in methods else None
        orders = {}
        if "lexical" in methods:
            orders["lexical"] = lexical
        if "dense" in methods:
            orders["dense"] = dense
        if "hybrid" in methods:
            orders["hybrid"] = [rank_rrf(left,right) for left,right in zip(lexical,dense,strict=True)]
        return {name:[[self.ids[i] for i in row[:128]] for row in value] for name, value in orders.items()}


def timing(lexical, gtr, search, queries, runtime):
    summaries = {}
    for width in runtime["timing_batch"]:
        samples = {arm:[] for arm in ARMS}
        for rep in range(runtime["warmups"] + runtime["repetitions"]):
            batch = [queries[(rep*width+i)%len(queries)] for i in range(width)]
            offset = rep % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                _, milliseconds = measured(gtr, lambda: search.search(batch, [arm]))
                if rep >= runtime["warmups"]:
                    samples[arm].append(milliseconds)
        summaries[str(width)] = {key:lexical.interval_ms(value) for key,value in samples.items()}
    return summaries


def rank(lexical, assets_root):
    import torch
    import transformers

    lock = check(lexical)
    rt = lock["runtime"]
    assert rt["python"] == platform.python_version() and rt["numpy"] == np.__version__
    assert rt["torch"] == torch.__version__ and rt["transformers"] == transformers.__version__
    assert verify_assets(lexical, assets_root) == lock["encoder"]
    assert lexical.digest(assets_root / "assets.json") == lock["assets_manifest_sha256"]
    for name,pin in lock["prepared_blind_files_sha256"].items():
        assert lexical.digest(PRIVATE / name) == pin
    banks = lexical.read_gzip(PRIVATE / "banks.json.gz")
    assert sha256(lexical.packed(banks)).hexdigest() == lock["source_bank_sha256"]
    inputs = lexical.read_gzip(PRIVATE / "blind-queries.json.gz")
    gtr, load_ms = measured(None, lambda:GTR(assets_root / "model",rt["device"]))
    gtr.sync()
    ((texts, mappings), mapping_ms) = measured(None, lambda:content_map(banks))
    ((pooled, rows), encoding_ms) = measured(gtr,lambda:candidate_cache(gtr,texts,mappings,rt["candidate_batch"]))
    cold = {"model_load_and_place_host_ms":load_ms,"hash_text_preparation_ms":mapping_ms,"global_cold_tokenize_and_encode_ms":encoding_ms,
            "unique_passages":len(texts),"candidate_instances":sum(len(bank["profiles"]) for bank in banks)}
    matches, capture_timings = {}, []
    full_lexical = full_ranker(lexical)
    for bank,(ids, hashes) in zip(banks,mappings,strict=True):
        cutoff = bank["ordinal"]
        q = [(request,words) for request,(ordinal,words) in inputs.items() if ordinal == cutoff]
        assert len(q) == 2*N
        index, build_ms = measured(None, lambda:lexical.Index(bank["profiles"]))
        vectors, materialize_ms = measured(gtr,lambda:pooled[gtr.torch.tensor([rows[h] for h in hashes],device=rt["device"])])
        search = Search(gtr,ids,vectors,index,full_lexical)
        body = [(request,words) for request,words in q if tuple(words) not in index.exact]
        assert len(body) == N
        _, first_query_ms = measured(gtr,lambda: search.search([body[0][1]], ARMS))
        warm = timing(lexical,gtr,search,[words for _,words in body],rt)
        for start in range(0,len(q),rt["accuracy_query_batch"]):
            batch = q[start:start+rt["accuracy_query_batch"]]
            found = search.search([words for _,words in batch],ARMS)
            for i,(request,words) in enumerate(batch):
                matches[request] = {"capture":cutoff,"exact":index.exact.get(tuple(words),[]),
                                    **{key:value[i] for key,value in found.items()}}
        capture_timings.append({"capture":cutoff,"candidates":len(ids),"cpu_lexical_index_build_ms":build_ms,
                                "dense_materialization_ms":materialize_ms,"first_combined_query_in_capture_ms":first_query_ms,
                                "body_only_steady_batch_ms":warm,
                                "timed_request_set_sha256":sha256(lexical.packed(sorted(request for request,_ in body))).hexdigest()})
    assert len(matches)==4*N
    path = PRIVATE / "ranks.json.gz"
    sha = lexical.write_new(path,{"ranked":matches,"cold":cold,"timing":capture_timings},compressed=True)
    lexical.write_new(ROOT / "rank-seal.json",{"sha256":sha,"lock_sha256":lexical.digest(LOCK)})


def score(lexical, out):
    lock = check(lexical)
    seal = lexical.read(ROOT / "rank-seal.json")
    path = PRIVATE / "ranks.json.gz"
    assert seal["sha256"] == lexical.digest(path) and seal["lock_sha256"] == lexical.digest(LOCK)
    results = lexical.read_gzip(path)
    prep = prep_body_receipt(lexical)
    prior_path = BODY / "restricted/ranks.json.gz"
    prior_seal = lexical.read(BODY / "rank-seal.json")
    assert lexical.digest(prior_path) == prior_seal["rank_bytes_sha256"]
    previous = lexical.read_gzip(prior_path)["results"]
    labels_path = BODY / "restricted/paired-labels.json.gz"
    assert lexical.digest(labels_path) == prep["private_projection_sha256"]["paired-labels.json.gz"]
    cases = lexical.read_gzip(labels_path)
    assert len(cases)==N
    ranks = results["ranked"]
    assert set(ranks) == set(previous)
    for request in ranks:
        assert ranks[request]["lexical"] == previous[request]["bm25_trigram_rrf"]
        assert ranks[request]["exact"] == previous[request]["exact"] and ranks[request]["capture"] == previous[request]["capture"]
    by_lane, paired = {}, {}
    for lane in ("body","verbatim"):
        joint = {arm:{str(k):Counter() for k in DEPTHS} for arm in ARMS}
        comparisons = {f"{arm}_vs_lexical":{str(k):Counter() for k in DEPTHS} for arm in ("dense","hybrid")}
        for case in cases.values():
            views = case["pair"]
            for view in views:
                value = ranks[view[lane]]
                assert value["capture"] == view["capture"]
                assert value["exact"] == ([view["target"]] if lane=="verbatim" else [])
                assert all(len(value[arm]) == len(set(value[arm])) == DEPTHS[-1] for arm in ARMS)
            for k in DEPTHS:
                successes = {}
                for arm in ARMS:
                    a,b = (v["target"] in ranks[v[lane]][arm][:k] for v in views)
                    joint[arm][str(k)].update({"early":a,"late":b,"joint":a and b})
                    successes[arm] = a and b
                for arm in ("dense","hybrid"):
                    name = ("both" if successes["lexical"] else "arm_only") if successes[arm] else ("lexical_only" if successes["lexical"] else "neither")
                    comparisons[f"{arm}_vs_lexical"][str(k)][name] += 1
        by_lane[lane] = joint
        paired[lane] = comparisons
    prior = lexical.read(BODY / "aggregate-receipt.json")
    assert all(by_lane["body"]["lexical"][str(k)]["joint"] == prior["body_only_query_recall"]["bm25_trigram_rrf"]["joint"][str(k)] for k in DEPTHS)
    for row in results["timing"]:
        pool = sorted(view["body"] for item in cases.values() for view in item["pair"] if view["capture"] == row["capture"])
        assert len(pool)==N and row["timed_request_set_sha256"] == sha256(lexical.packed(pool)).hexdigest()
    lexical.write_new(out,{"protocol":lock["protocol"],"lock_sha256":lexical.digest(LOCK),"rank_sha256":seal["sha256"],
        "paired_body_and_verbatim_cases":N,"both_captures":2,"description_ml_transfer_claim":"One development publication block. Associated target; shared metadata authorship and no independent semantic adjudication.",
        "lexical_top128_rank_records_exactly_replayed":len(ranks),"recall_counts":by_lane,"paired_joint_outcomes":paired,
        "prior_dice_body_recall":prior["body_only_query_recall"]["mean_token_trigram_dice"],
        "cold_ms_and_cache":results["cold"],"timing_by_capture":results["timing"],"runtime":lock["runtime"],
        "new_network_acquisitions":0,"natural_evaluation_sources_opened":0,"models_trained":0})


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","freeze","prepare","rank","score"))
    parser.add_argument("--device",choices=("mps","cpu","cuda"),default="mps")
    parser.add_argument("--assets",type=Path,default=ROOT.parent/"gtr_base_assets")
    parser.add_argument("--lexical-source",type=Path,default=E040/"scout.py")
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=parser.parse_args()
    lexical=load_lexical(args.lexical_source)
    assert lexical.digest(args.lexical_source)==E040_SOURCE
    if args.stage=="fixture":
        fixture(lexical)
    elif args.stage=="freeze":
        freeze(lexical,args.assets,args.device)
    elif args.stage=="prepare":
        prepare(lexical)
    elif args.stage=="rank":
        rank(lexical,args.assets)
    else:
        score(lexical,args.output)


if __name__=="__main__":
    main()
