"""Score fixed typed game queries with matched frozen readers."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = ("development-primary", "development-guard", "test-primary", "test-guard")
ARMS = ("kam", "dot")
SEEDS = (731201, 731211, 731221)
RECIPE = "lower_lr_kl05"
BASE = "untouched"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def external(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CudaReader:
    def __init__(self, loader, root):
        helper = external("inherited_local_llama", loader)
        from kam_pretrained_adapters import mixed_precision

        self.reader = helper.Reader(root)
        self.mixed_precision = mixed_precision
        self.torch = self.reader.torch
        self.codec = self.reader.codec
        self.model = self.reader.model
        self.labels = [self.codec.encode(a, add_special_tokens=False) for a in "ABC"]
        assert all(len(ids) == 1 for ids in self.labels)
        self.labels = [item[0] for item in self.labels]
        assert len(set(self.labels)) == 3
        self.root = root
        self.runtime = self.reader.runtime
        self.stack = None

    def encode(self, prompt):
        chat = self.codec.apply_chat_template([{"role":"user", "content":prompt}],
                                             tokenize=False, add_generation_prompt=True)
        encoded = self.codec.encode(chat, add_special_tokens=False)
        assert 0 < len(encoded) < 512
        for a, token in zip("ABC",self.labels,strict=True):
            assert self.codec.encode(chat+a, add_special_tokens=False) == encoded + [token]
        return encoded

    @contextmanager
    def checkpoint(self, arm, seed):
        if arm == BASE:
            yield {"arm":BASE}
            return
        from kam_adapter_preservation import digest as digest_checkpoint, key, layers_for
        from kam_pretrained_adapters import AdapterStack

        assert arm in ARMS and seed in SEEDS
        path = self.root/f"adapter-{key(seed,RECIPE,arm)}.pt"
        saved = self.torch.load(path, map_location="cuda", weights_only=True)
        identity = saved["identity"]
        assert (identity["arm"], identity["seed"], identity["recipe"]) == (arm,seed,RECIPE)
        assert identity["revision"] == self.runtime["revision"]
        assert identity["model_fingerprints"] == (self.root/"model-sha256.txt").read_text()
        self.stack = AdapterStack(self.model, arm, seed=seed, layers=layers_for(self.model))
        self.stack.modules.load_state_dict(saved["adapter"])
        self.stack.modules.eval()
        self.stack.modules.requires_grad_(False)
        try:
            yield {"arm":arm,"seed":seed,"recipe":RECIPE,"checkpoint_sha256":digest_checkpoint(path),
                   "trainable_parameter_count":sum(p.numel() for p in self.stack.modules.parameters())}
        finally:
            self.stack.close()
            self.stack = None

    def read(self, prompts, full_reference=False):
        torch = self.torch
        ids = [self.encode(text) for text in prompts]
        widths = [len(x) for x in ids]
        width = max(widths)
        pad = self.codec.pad_token_id
        x = torch.tensor([seq+[pad]*(width-len(seq)) for seq in ids], device="cuda")
        mask = torch.tensor([[1]*n+[0]*(width-n) for n in widths],device="cuda")
        final = (torch.arange(len(ids), device="cuda"), torch.tensor(widths, device="cuda")-1)
        if self.stack is not None:
            self.stack.context(mask.to(torch.bool), False)
        try:
            with torch.inference_mode(), self.mixed_precision():
                if full_reference:
                    values = self.model(input_ids=x,attention_mask=mask,use_cache=False).logits[final]
                else:
                    states = self.model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state[final]
                    values = self.model.lm_head(states)
                picked = values[:,self.labels].float().cpu().numpy()
        finally:
            if self.stack is not None:
                self.stack.reset()
        return picked,widths


class MetalReader:
    def __init__(self, loader, root):
        module = external("inherited_smollm", loader)
        self.reader = module.Larger(root)
        self.codec = self.reader.tokenizer
        labels = [self.codec.encode(x, add_special_tokens=False) for x in "ABC"]
        assert all(len(ids) == 1 for ids in labels) and len({x[0] for x in labels}) == 3
        self.label_ids = [x[0] for x in labels]
        self.reader.labels = self.reader.mx.array(self.label_ids)
        self.runtime = self.reader.runtime

    @contextmanager
    def checkpoint(self, arm, seed):
        assert arm==BASE and seed is None
        yield {"arm":BASE}

    def read(self, prompts, full_reference=False):
        ids = []
        for prompt in prompts:
            chat=self.codec.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                                add_generation_prompt=True,enable_thinking=False)
            encoded=self.codec.encode(chat,add_special_tokens=False)
            assert 0 < len(encoded) < 512
            for a,token in zip("ABC",self.label_ids,strict=True):
                assert self.codec.encode(chat+a,add_special_tokens=False)==encoded+[token]
            ids.append(encoded)
        return self.reader.read(ids,full_reference=full_reference),[len(x) for x in ids]


def canary(reader):
    prompts=["Choose A, B, or C. A. A cat. B. A dog. C. No animal. Which is a cat? Answer A/B/C.",
             "A. One. B. Three. C. No option. Which option gives 3? Answer A/B/C.",
             "Look for a planet. A. Pine. B. Oak. C. None of these. Answer A/B/C.",
             "A. Nine. B. Eight. C. No option. Which option gives 9? Answer A/B/C."]
    expected,widths=reader.read(prompts,full_reference=True)
    measured,n=reader.read(prompts)
    assert widths==n and expected.shape==measured.shape==(4,3)
    reference = [argmax(z) for z in expected]
    result = [argmax(z) for z in measured]
    assert reference==result
    return {"values":12,"bit_matches":int((expected.view(np.uint32)==measured.view(np.uint32)).sum()),
            "max_abs_error":float(abs(expected-measured).max()),"choice_or_tie_changes":0}


def argmax(z):
    best=np.flatnonzero(z==np.max(z))
    return int(best[0]) if len(best)==1 else -1


def read_panel(reader, rows, label_count):
    start=perf_counter()
    output=[]
    times, tokens = [],[]
    seen=set()
    for episode in rows:
        scores=[]
        views=episode["views"]
        assert episode["episode_id"] not in seen and len(views) in (16,24)
        seen.add(episode["episode_id"])
        for offset in range(0,len(views),4):
            chunk=views[offset:offset+4]
            first=perf_counter()
            logits,n=reader.read([x["prompt"] for x in chunk])
            times.append(perf_counter()-first)
            tokens.extend(n)
            assert logits.shape==(4,3) and np.isfinite(logits).all()
            for view,z in zip(chunk,logits,strict=True):
                scores.append({"id":view["id"],"z":z[:label_count].tolist(),"alignment":view["alignment"]})
        output.append({"episode_id":episode["episode_id"],"season":episode["season"],"views":scores})
    total=perf_counter()-start
    return output,{"B4_batches":len(times), "wall":total, "B4_median":float(np.median(times)),
                   "B4_p95":float(np.quantile(times,.95)), "tokens":sum(tokens), "tokens_per_second":sum(tokens)/total}


def lock(work):
    pinned=load(work/"trial-lock.json")
    assert pinned["score_sha256"]==digest(Path(__file__)) and pinned["protocol_sha256"]==digest(HERE/"protocol.json")
    return pinned


def score(work, backend, loader, model, names):
    pinned=lock(work)
    assert pinned["loaders"][backend]==digest(loader)
    if backend=="cuda":
        from kam_adapter_preservation import digest as digest_checkpoint, key
        for a in ARMS:
            for seed in SEEDS:
                path=model/f"adapter-{key(seed,RECIPE,a)}.pt"
                assert digest_checkpoint(path)==pinned["adapter_pins"][f"{a}-{seed}"]
    reader=(CudaReader if backend=="cuda" else MetalReader)(loader,model)
    assignments = [(BASE,None)] if backend=="metal" else [(BASE,None)] + [(a,s) for s in SEEDS for a in ARMS]
    chosen=[(a,s,BASE if a==BASE else f"{a}-{s}") for a,s in assignments]
    chosen=[(a,s,tag) for a,s,tag in chosen if not names or tag in names]
    checked={}
    for arm,seed,tag in chosen:
        with reader.checkpoint(arm,seed):
            checked[tag]=canary(reader)
    save(work/"all-reader-generated-canaries.json",checked)
    print("Completed generated projection canaries for all",len(checked),"readers.",flush=True)
    produced = {}
    for arm,seed,tag in chosen:
        with reader.checkpoint(arm,seed) as meta:
            receipt={"runtime":reader.runtime,"model":meta,"canary":checked[tag],"timing":{},"panels":{}}
            for name in SETS:
                p=work/"blind"/(name+".json")
                assert digest(p)==pinned["blind"][name]
                rows=load(p)
                assert len(rows)==20
                outcomes, timing=read_panel(reader,rows,2 if name.endswith("primary") else 3)
                receipt["panels"][name]=outcomes
                receipt["timing"][name]=timing
            output=work/("private-"+tag+".json")
            save(output,receipt)
            produced[tag]=digest(output)
            print("Scored",tag,"in all four panels.",flush=True)
    assert produced and (not names or set(names)==set(produced))
    save(work/"score-seal.json",{"raw_sha256":produced,"trial_lock_sha256":digest(work/"trial-lock.json"),
                                "gold_read":False,"backend":backend})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=("metal","cuda"), required=True)
    parser.add_argument("--loader", type=Path,required=True)
    parser.add_argument("--model", type=Path,required=True)
    parser.add_argument("--only",nargs="+")
    a=parser.parse_args()
    score(a.work,a.backend,a.loader,a.model,a.only)
