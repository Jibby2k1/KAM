"""Generated-only independent checks for the E355 weight and projection scope."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import torch

from head_e355 import TENSOR, head_region, load_head
from projection_e355 import (
    BATCHES, CANDIDATE_COUNTS, CANDIDATE_IDS, FAMILIES, LANES, TILE, binary64_fixture,
    check_case, compare, input_census, make_states, pack, qualify, same_bits, timing_summary,
)
from run_e355 import PROTOCOL, STUDY, canonical, verify_token_vocabulary


SHAPE=(512,80)
FILE="model-00004-of-00004.safetensors"


def digest(data):
    return sha256(data).hexdigest()


def toy_weight():
    return ((torch.arange(SHAPE[0]*SHAPE[1],dtype=torch.float32).view(SHAPE) %37)-18).div(32).to(torch.bfloat16)


def fake_shard(weight, *, dtype="BF16", overlapping=False):
    payload=weight.contiguous().view(torch.int16).numpy().tobytes()
    prefix=bytes(range(8))
    tail=bytes([47,88,160,120])
    begin=len(prefix)
    end=begin+len(payload)
    metadata={
        "opaque_first_tensor":{"dtype":"F32","shape":[2],"data_offsets":[0,begin]},
        TENSOR:{"dtype":dtype,"shape":list(weight.shape),"data_offsets":[begin,end]},
        "opaque_last_tensor":{"dtype":"I32","shape":[1],"data_offsets":[end-int(overlapping),end+len(tail)]},
        "__metadata__":{"format":"pt"},
    }
    json_head=json.dumps(metadata,sort_keys=True,separators=(",",":")).encode()
    body=json_head+b" "*(-len(json_head) % 8)
    return struct.pack("<Q",len(body))+body+prefix+payload+tail


def fake_model(path, shard):
    index={"weight_map":{TENSOR:FILE,"opaque_first_tensor":FILE,"separate_tensor":"model-00001-of-00004.safetensors"}}
    config={"model_type":"llama","architectures":["LlamaForCausalLM"],"vocab_size":SHAPE[0],
            "hidden_size":SHAPE[1],"tie_word_embeddings":False,"torch_dtype":"bfloat16"}
    files={FILE:shard,"config.json":canonical(config),"model.safetensors.index.json":canonical(index)}
    for name,raw in files.items():
        (path/name).write_bytes(raw)
    return {name:digest(raw) for name,raw in files.items()}


def sample_timing(value):
    return {"wall_us":[value]*len(FAMILIES),"event_us":[value/2]*len(FAMILIES),
            "round_indices":list(range(len(FAMILIES)))}


class Fixture(unittest.TestCase):
    def test_token_vocabulary_abcd_registry_and_wrong_pin(self):
        with TemporaryDirectory() as work:
            path=Path(work)/"tokenizer.json"
            content=canonical({"model":{"type":"BPE","vocab":{"Ġ"+ch:i for ch,i in zip("ABCD",CANDIDATE_IDS)}}})
            path.write_bytes(content)
            self.assertEqual(verify_token_vocabulary(path,digest(content)),list(CANDIDATE_IDS))
            with self.assertRaisesRegex(ValueError,"SHA256_changed"):
                verify_token_vocabulary(path,digest(b"wrong bytes"))

    def test_complete_owning_shard_and_only_head_payload(self):
        w=toy_weight()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            raw=fake_shard(w)
            pins=fake_model(path,raw)
            loaded,receipt=load_head(torch,path,pins,device="cpu",shape=SHAPE)
            self.assertTrue(same_bits(torch,w,loaded))
            self.assertTrue(receipt["only_lm_head_tensor_payload_decoded"])
            self.assertEqual(receipt["owning_shard_sha256"],digest(raw))
            self.assertEqual(receipt["lm_head_payload_bytes"],w.numel()*2)
            self.assertFalse((path/"model-00001-of-00004.safetensors").exists())
            other_byte_bad=bytearray(raw)
            other_byte_bad[-1]^=1
            (path/FILE).write_bytes(other_byte_bad)
            with self.assertRaisesRegex(ValueError,"complete_owning_shard_SHA256_changed"):
                load_head(torch,path,pins,device="cpu",shape=SHAPE)

    def test_bad_header_dtype_and_alias_fail_even_with_matching_digest(self):
        w=toy_weight()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            for raw,wanted in ((fake_shard(w,dtype="F16"),"BF16_storage_or_shape"),
                               (fake_shard(w,overlapping=True),"overlap_or_hole")):
                pins=fake_model(path,raw)
                with self.assertRaisesRegex(ValueError,wanted):
                    load_head(torch,path,pins,device="cpu",shape=SHAPE)
            with (path/FILE).open("rb") as stream:
                with self.assertRaises(ValueError):
                    head_region(stream,10,SHAPE)

    def test_exact_packed_coordinates_and_zero_scatter(self):
        w=toy_weight()
        for n in CANDIDATE_COUNTS:
            ids=CANDIDATE_IDS[:n]
            buffers,receipt=pack(torch,w,ids)
            minimal,tile,native,padded=buffers
            self.assertEqual(native.tolist(),list(ids))
            self.assertEqual(padded.tolist(),[106,42,100,39][:n])
            self.assertEqual(receipt["contiguous_candidates"]["persistent_weight_bytes"],n*SHAPE[1]*2)
            self.assertEqual(tuple(tile.shape),(TILE,SHAPE[1]))
            for dest in range(TILE):
                if dest in padded.tolist():
                    expected=w[native[padded.tolist().index(dest)]]
                    self.assertTrue(same_bits(torch,tile[dest],expected))
                else:
                    self.assertTrue(bool((tile[dest].view(torch.int16)==0).all()))
            self.assertTrue(same_bits(torch,minimal,w[list(ids)]))
        with self.assertRaisesRegex(ValueError,"mod128_addresses_collide"):
            pack(torch,w,(10,138))

    def test_complete_generated_panel_cancellation_and_CPU_readout(self):
        w=toy_weight()
        chosen=w[list(CANDIDATE_IDS[:2])]
        buffers,_=pack(torch,w,CANDIDATE_IDS[:2])
        for batch in BATCHES:
            states=make_states(torch,batch,SHAPE[1],chosen)
            replay=make_states(torch,batch,SHAPE[1],chosen)
            self.assertEqual(tuple(states),FAMILIES)
            self.assertTrue(all(same_bits(torch,x,replay[k]) for k,x in states.items()))
            self.assertEqual(input_census(torch,states["zero",1.])["negative_zero_bits"],0)
            self.assertGreater(input_census(torch,states["signed_zero",1.])["negative_zero_bits"],0)
            self.assertEqual(input_census(torch,states["one_coordinate",1.])["nonzero_entries"],batch)
            for (family,scale),x in states.items():
                self.assertEqual(tuple(x.shape),(batch,1,SHAPE[1]))
                result=check_case(torch,x,w,buffers,CANDIDATE_IDS[:2],family)
                self.assertTrue(result["all_stock_repeats_exact"])
                self.assertEqual(result["stock_candidate_values"],batch*2)
                if family=="two_coordinate_cancellation":
                    self.assertTrue(bool((x[:,0,:].double().matmul(chosen[0].double())==0).all()))
                    self.assertEqual(result["cancellation_probe_zero_A_projection_rows"],batch)
        separate=binary64_fixture(torch,states["random",1.],w,buffers)
        self.assertEqual(separate["measured_values"],32)
        self.assertTrue(separate["reference_sums_use_math_fsum_over_exact_BF16_operand_products"])

    def test_raw_signed_zero_numerics_and_original_reverse_decisions(self):
        a=torch.tensor([[0.,0.,-1.],[1.,1.,1.],[-.125,0.,0.]],dtype=torch.bfloat16)
        b=torch.tensor([[-0.,1.,-1.],[1.,1.,.75],[.125,0.,0.]],dtype=torch.bfloat16)
        r=compare(torch,a,b)
        self.assertEqual((r["raw_BF16_bit_mismatch_count"],r["numeric_mismatch_count"],
                          r["signed_zero_only_mismatch_count"]),(4,3,1))
        self.assertEqual((r["negative_delta_count"],r["positive_delta_count"]),(1,2))
        self.assertEqual(r["orders"]["original"]["canonical_winner_changes"],2)
        self.assertEqual(r["orders"]["reversed"]["canonical_winner_changes"],2)
        self.assertEqual(r["orders"]["original"]["top_tie_presence_changes"],2)
        self.assertEqual(r["orders"]["reversed"]["top_argmax_set_changes"],3)

    def test_paired_wall_gate_amortization_and_any_bit_miss(self):
        pack_receipt={name:{"one_time_wall_s":.000016} for name in LANES[1:]}
        timing=timing_summary({name:sample_timing(10. if name == LANES[0] else 9.) for name in LANES},pack_receipt)
        a=timing["contiguous_candidates"]
        self.assertEqual(a["median_paired_candidate_over_stock_wall_ratio"],.9)
        self.assertEqual(a["wall_median_us_including_amortized_pack"],{"1":25.,"16":10.,"128":9.125})
        def result():
            return {"timing":deepcopy(timing),
                    "numerics":[{"family":f,"scale":s,"all_stock_repeats_exact":True,
                                 "lanes":{arm:{"stock_before_and_after_exact":True,
                                               "same_shape_alternative_repeat_exact":True,
                                               "raw_BF16_bit_mismatch_count":0}
                                          for arm in LANES[1:]}} for f,s in FAMILIES]}
        records={k:{b:result() for b in BATCHES} for k in CANDIDATE_COUNTS}
        self.assertTrue(all(qualify(records)["method_pass_at_all_registered_candidate_counts"].values()))
        records[2][8]["timing"]["contiguous_candidates"]["median_paired_candidate_over_stock_wall_ratio"]=.99
        records[2][8]["timing"]["contiguous_candidates"]["median_paired_wall_fraction_saved"]=1.-.99
        decisions=qualify(records)
        self.assertEqual(decisions["by_candidate_count"]["2"]["contiguous_candidates"]
                         ["at_least_10_percent_synchronized_wall_saved_batch_sizes"],[1,2,16])
        self.assertFalse(decisions["method_pass_at_all_registered_candidate_counts"]["contiguous_candidates"])
        records[3][16]["numerics"][-1]["lanes"]["zero_padded_128"]["raw_BF16_bit_mismatch_count"]=1
        self.assertFalse(qualify(records)["method_pass_at_all_registered_candidate_counts"]["zero_padded_128"])


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Fixture)
    run=unittest.TextTestRunner(verbosity=2).run(suite)
    if not run.wasSuccessful():
        raise SystemExit(1)
    if a.receipt:
        with a.receipt.open("xb") as fp:
            fp.write(canonical({
                "study":STUDY,"protocol_sha256":PROTOCOL,"generated_only":True,
                "all_tests_passed":True,"tests_run":run.testsRun,"candidate_ids":list(CANDIDATE_IDS),
                "tested_stage_only_no_native_tensor":True,
                "numerical_projection_CPU_scope_has_no_CUDA_latency_or_native_parity_claim":True,
            }))


if __name__=="__main__":
    main()
