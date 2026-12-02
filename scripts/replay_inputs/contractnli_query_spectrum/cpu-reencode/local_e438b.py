"""Owner-local query-only E419 CPU replay. Never opens the original HPG feature archives."""
from argparse import ArgumentParser
from contextlib import ExitStack
from importlib import metadata
import os
from pathlib import Path
import platform
import stat
import sys
from time import perf_counter

import numpy as np
import spectrum_e438 as g

ROOT=Path(__file__).resolve().parent
PROTOCOL="dac543d114e16e111d69ab810b72ce89af58e63c90ec049e51d8e362481a3892"
ASSET_OWNER_PROFILE_SHA="99473f5b7e27a2acf710229d4643e2e2e0653d720ed15c30ba06df453b9a1042"
ENCODER_SOURCE={"E5_LOCK.json":"23b011c841d0802e32fe7e07ab23af60b02c6c8556321540ed9ba96eaecb787d",
                "LONG_INPUT_POLICY.md":"38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4",
                "embed_finqa_e5.py":"3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e"}


def implementation():
    folder=ROOT/"encoder-source"
    with ExitStack() as stack:
        stack.enter_context(g.checked_file(ROOT/"PROSPECTIVE_E438B.md",PROTOCOL,2**18))
        stack.enter_context(g.checked_file(ROOT/"PROSPECTIVE_E438.md",g.PROTOCOL,2**18))
        for name,pin in ENCODER_SOURCE.items():
            stack.enter_context(g.checked_file(folder/name,pin,2**18))
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTORCH_ENABLE_MPS_FALLBACK="0")
    sys.path.insert(0,str(folder))
    import embed_finqa_e5 as exact
    profile=g.safe_json(folder/"local-profile.safe.json",ASSET_OWNER_PROFILE_SHA)
    runtime={"arch":platform.machine(),"operating_system":platform.platform(),"python":platform.python_version(),
             "numpy":np.__version__,"torch":str(exact.torch.__version__),**{
                 k:metadata.version(k) for k in ("transformers","tokenizers","safetensors")}}
    g.require(profile["study"]=="kam-e419-local-fp32-portability-v1"
              and profile["encoder_revision"]==g.REVISION and profile["source_sha256"]==ENCODER_SOURCE
              and profile["load"]["weights_all_asset_sha256_verified"] is True
              and profile["cpu"]["1"]["raw_and_normalized_same_shape_repeats_bitwise"] is True
              and all(profile["runtime"][k]==v for k,v in runtime.items()),"qualified_local_CPU_stack")
    return exact,runtime,profile["load"]["attention_implementation"]


def read_role_queries(role, directory, metadata, exact, query_prefix):
    p=directory.stat(follow_symlinks=False)
    g.require(role in g.ROLES and stat.S_ISDIR(p.st_mode) and stat.S_IMODE(p.st_mode)==0o700
              and p.st_uid==os.geteuid() and directory==directory.resolve(),"exact_owner_query_directory")
    token=g.safe_json(directory/"token-receipt.safe.json",metadata["token_receipt_sha256"])
    g.require(token["study"]=="kam-contractnli-e430-centered-span-v1" and token["role"]==role
              and token["questions"]==g.ROLES[role] and token["unique_query_tokens"]==g.NATIVE_TEMPLATES
              and token["encoder_revision"]==g.REVISION and token["tokenizer_sha256"]==g.TOKENIZER
              and token["long_input_policy_sha256"]==g.LONG and token["no_truncation"] is True
              and token["gold_or_model_scores_opened"] is False
              and token["source_safe_sha256"]==metadata["source_safe_sha256"]
              and token["blind_input_sha256"]==metadata["blind_input_sha256"]
              and token["tokens_sha256"]==metadata["tokens_sha256"],"exact_E430_query_token_source")
    with g.checked_file(directory/"tokens.private.npz",metadata["tokens_sha256"],256*1024**2,private=True) as stream:
        with np.load(stream,allow_pickle=False) as packed:
            g.require(len(packed.files)==len(g.NUMERIC) and set(packed.files)==g.NUMERIC,"exact_E430_token_order_ABI")
            idx=g.role_template_index(packed,g.ROLES[role],g.NATIVE_TEMPLATES,token["query_unique_token_total"])
            queries=exact.read_sequences(packed,"query",token,query_prefix)
    g.require(sum(len(q)>512 for q in queries)==token["long_query_sequences"],"exact_E419_query_overlength_count")
    return queries,idx


def load_real(args, exact, expected_impl):
    torch=exact.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    for file,pin in exact.LOCK["files"].items():
        with g.checked_file(args.assets/file,pin,160*1024**2):
            pass
    tokenizer=exact.Tokenizer.from_file(str(args.assets/"tokenizer.json"))
    prefix={r:tuple(tokenizer.encode(r+": ",add_special_tokens=False).ids) for r in ("query","passage")}
    g.require(all(len(x)==2 for x in prefix.values()),"verified_E419_prefix_dimensions")
    path=perf_counter()
    model=exact.AutoModel.from_pretrained(args.assets,local_files_only=True,trust_remote_code=False,
                                         use_safetensors=True,torch_dtype=torch.float32)
    model.eval().requires_grad_(False).to(torch.device("cpu"))
    g.require(model.config.hidden_size==384 and model.config.max_position_embeddings==512
              and model.config._attn_implementation==expected_impl
              and all(p.dtype==torch.float32 and p.device.type=="cpu" and not p.requires_grad
                      for p in model.parameters()),"CPU_FP32_E419_model_and_backend")
    return exact.FrozenEncoder(model,torch.device("cpu")),prefix,perf_counter()-path


def encode_roles(encoder, role_inputs):
    result={}
    clocks={}
    for name,(query,index) in role_inputs.items():
        ordered,gauge=encoder.encode(query)
        repeat,c2=encoder.encode(query)
        g.require(np.array_equal(ordered.view(np.uint32),repeat.view(np.uint32))
                  and all(gauge[k]==c2[k] for k in gauge if k!="encode_wall_s"),"query_role_encoder_repeat_bits")
        clocks[name]={**gauge,"second_encode_wall_s":c2["encode_wall_s"],"role_repeat_bitwise":True}
        result[name]=(ordered,index)
    fit,tune,_=g.align(result["fit"],result["tuning"])
    geo,_=g.compare_geometry(fit,tune)
    return geo,clocks


def main(args):
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        g.require(os.environ.get(k)=="1","explicit_single_CPU_thread_environment")
    g.require(not args.output.exists(),"fresh_geometry_output_required")
    begin=perf_counter()
    parent=g.authenticate_parent(args.parent_selection)
    exact,runtime,attention=implementation()
    encoder,prefix,model_s=load_real(args,exact,attention)
    canary=encoder.canary(prefix["passage"])
    role_inputs={r:read_role_queries(r,p,parent[r],exact,prefix["query"])
                 for r,p in (("fit",args.fit_token_dir),("tuning",args.tuning_token_dir))}
    geo,clock=encode_roles(encoder,role_inputs)
    report={**geo,"study":"kam-e438b-query-only-local-encoder-v1","protocol_sha256":PROTOCOL,
            "source_only_e438_a_protocol_sha256":g.PROTOCOL,"e430_selection_sha256":g.PARENT,
            "local_encoder_source_sha256":ENCODER_SOURCE,"qualified_local_profile_sha256":ASSET_OWNER_PROFILE_SHA,
            "token_input_bindings":{r:{k:parent[r][k] for k in ("token_receipt_sha256","tokens_sha256","source_safe_sha256")}
                                      for r in g.ROLES},
            "runtime":runtime,"device":"cpu","encoder_dtype":"FP32","attention_implementation":attention,
            "encoder_intraop_threads":1,"encoder_interop_threads":1,"generated_encoder_canary":canary,
            "query_only_encoding_clocks":clock,"cpu_model_load_s":model_s,"wall_s":perf_counter()-begin,
            "full_public_asset_digests_verified":True,"original_HPG_feature_arrays_opened":0,
            "native_candidate_or_passage_members_decoded":0,"labels_or_held_results_opened":0,
            "native_scorer_training_or_evaluation_executed":False,"cpu_replay_is_original_HPG_parity_claim":False}
    args.output.mkdir(mode=0o700)
    print(g.write_new(args.output/"geometry-cpu.safe.json",g.canonical(report)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("parent-selection","assets","fit-token-dir","tuning-token-dir","output"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
