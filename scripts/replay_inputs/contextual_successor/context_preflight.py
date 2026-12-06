"""Check causal contextual state extraction before fitting any successor scorer."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from probe import numpy_data, sources
from score_cross import pinned_model

WIDTH = 32
LAYERS = (0, 2, 4, 6)


def examples(tape, texts):
    cases = []
    targets = tape["windows"][:,65:]
    for group in sorted(set(tape["groups"]))[:8]:
        text = texts[group]
        lookup = {text[j:j+129].astype(np.uint16).tobytes(): j for j in range(0,len(text)-128,64)}
        found = False
        for row in np.flatnonzero(tape["groups"] == group):
            start = lookup[tape["windows"][row].astype(np.uint16).tobytes()]
            for step in range(63):
                t = start+65+step
                match = (tape["depth"][row,step]>0)&(tape["value"][row,step]==targets[row,step])
                indices = np.flatnonzero(match)
                positions = t - tape["age"][row,step,indices].astype(np.int64)
                if np.any(positions<WIDTH):
                    continue
                second = tape["second"][row,step,indices]
                if len(np.unique(second))<2:
                    continue
                np.testing.assert_array_equal(text[positions], targets[row,step])
                np.testing.assert_array_equal(text[positions+1], second)
                assert np.all(positions+1<t)
                assert text[t]==targets[row,step]
                cases.append((text[t-WIDTH:t+2], [text[p-WIDTH:p+2] for p in positions]))
                found = True
                break
            if found:
                break
        if not found:
            raise ValueError("missing ambiguous case")
    return cases


@torch.inference_mode()
def check(root, device):
    model_root = root/"subword-occurrence-write"
    model = pinned_model(model_root,device)
    tok = Tokenizer.from_file(str(model_root/"model/tokenizer.json"))
    held=json.loads((root/"common-pretrained-identity/held-source.json").read_text())
    joint=root/"retained-joint"
    jrec=json.loads((joint/"fit-source.json").read_text())
    tape=numpy_data(joint/"dev.npz",jrec["domains"]["dev"]["sha256"])
    cases=examples(tape,sources(root,"dev",tok,held))
    input_rows = [q for q, _ in cases] + [r for _, records in cases for r in records]
    windows = np.stack(input_rows).astype(np.int64)
    edited_future = windows.copy()
    edited_future[:,-2:] = (edited_future[:,-2:]+109) % model.config.vocab_size
    edited_older = windows.copy()
    edited_older[:,:-8] = np.roll(windows,1,axis=0)[:,:-8]
    data = np.concatenate([windows,edited_future,edited_older])
    features = {layer: [] for layer in LAYERS}
    for sub in np.array_split(data, 1+(len(data)//64)):
        tokens=torch.from_numpy(sub).to(device)
        state=model.transformer(tokens,use_cache=False,output_hidden_states=True).hidden_states
        for layer in LAYERS:
            features[layer].append(state[layer][:,WIDTH-1].float().cpu().numpy())
    report = {}
    for layer, vals in features.items():
        original, future, older = np.split(np.concatenate(vals), 3, axis=0)
        np.testing.assert_allclose(original,future,atol=1e-5,rtol=1e-5)
        diff = np.linalg.norm(original-older,axis=1)
        if layer == 0:
            np.testing.assert_array_equal(original,older)
        else:
            assert np.all(diff>1e-3),f"layer {layer} insensitive to every intended edit"
        report[str(layer)] = {"future_max_abs_delta":float(np.max(np.abs(original-future))),
                              "outer_edit_median_state_l2":float(np.median(diff))}
    return {"cases":len(cases),"records":len(windows)-len(cases),"layers":report,
            "device":str(device),"context_tokens":WIDTH,"scope":"causality fixture, no predictive labels scored"}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior_root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    a.output.write_text(json.dumps(check(a.prior_root,torch.device(a.device)),indent=2,sort_keys=True)+"\n")
