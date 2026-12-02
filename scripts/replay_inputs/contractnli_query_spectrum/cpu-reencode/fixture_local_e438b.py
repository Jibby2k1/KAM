"""Generated query-only ABI and unchanged E419 operations, with no model assets."""
import ast
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from generated_bundle_fixture import encode_bundle, expect_stop
import local_e438b as local
import spectrum_e438 as geo


class GeneratedModel:
    def __call__(self,input_ids,attention_mask,return_dict):
        assert return_dict and input_ids.dtype==attention_mask.dtype==torch.int64
        values=torch.nn.functional.one_hot(input_ids[:,3]%384,384).to(dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=values[:,None,:].expand(-1,input_ids.shape[1],-1))


def original_entrypoints():
    filename=local.ROOT/"encoder-source"/"embed_finqa_e5.py"
    with geo.checked_file(filename,local.ENCODER_SOURCE[filename.name],2**18) as raw:
        module=ast.parse(raw.read())
    want={"BUCKETS","require","chunks_for","read_sequences","FrozenEncoder"}
    retained=[]
    for m in module.body:
        if isinstance(m,(ast.FunctionDef,ast.ClassDef)) and m.name in want:
            retained.append(m)
        if isinstance(m,ast.Assign) and any(isinstance(v,ast.Name) and v.id=="BUCKETS" for v in m.targets):
            retained.append(m)
    assert len(retained)==len(want)
    env={"np":np,"torch":torch,"defaultdict":defaultdict,"perf_counter":perf_counter,
         "LOCK":{"dimension":384,"capacity":512}}
    exec(compile(ast.Module(retained,[]),str(filename),"exec"),env)
    return SimpleNamespace(**env)


def main():
    torch.set_num_threads(1)
    exact=original_entrypoints()
    encoder=exact.FrozenEncoder(GeneratedModel(),torch.device("cpu"))
    qprefix=(23032,1024)
    assert encoder.canary(qprefix)["padding_max_abs"]==0
    rng=np.random.default_rng(438111)
    Q=np.eye(17,384,dtype=np.float32)
    with TemporaryDirectory() as td:
        root=Path(td).resolve()
        roles={r:root/r for r in geo.ROLES}
        trap_files=("encoding.safe.json","features.private.npz")
        receipt={r:encode_bundle(path,r,rng.permutation(np.arange(17)),Q) for r,path in roles.items()}
        for p in roles.values():
            for t in trap_files:
                (p/t).unlink()
        stock={r:local.read_role_queries(r,path,receipt[r],exact,qprefix) for r,path in roles.items()}
        result,clocks=local.encode_roles(encoder,stock)
        assert result["status"]=="admitted" and result["matched_token_roles"]["same_feature_rows_bitwise"]==17
        assert result["fit"]["retained_condition_number"]==1 and result["fit"]["numerical_rank"]==17
        for info in clocks.values():
            assert info["logical_sequences"]==17 and info["forward_calls"]==1 and info["role_repeat_bitwise"] is True
        expect_stop("frozen role prefix or sequence boundary differs",lambda:
                    local.read_role_queries("fit",roles["fit"],receipt["fit"],exact,(1,2)))
        changed=receipt["fit"].copy()
        changed["tokens_sha256"]="0"*64
        expect_stop("exact_E430_query_token_source",lambda:
                    local.read_role_queries("fit",roles["fit"],changed,exact,qprefix))
    report={"study":"kam-e438b-generated-query-only-fixture-v1","stock_E419_encoder_canary_passed":True,
            "stock_CPU_packing_padded_role_replay_unchanged":True,"generated_unique_templates_per_role":17,
            "identical_aligned_rows_bitwise":17,"generated_rank":17,"wrong_token_prefix_and_pin_rejected":True,
            "candidate_members_poisoned_or_missing":True,"original_HPG_feature_arrays_opened":0,
            "native_assets_or_input_opened":0}
    print(json.dumps(report,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
