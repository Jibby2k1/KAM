"""CPU actual tiny Llama generated address and transplant invariants."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import write
from crossover import Decoder, audit
from distal_geometry import build
from generated_fixture import TinyCpuStack
from probe import full_fixture_rows


def main(path):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    config=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                       num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation="sdpa"
    model=LlamaForCausalLM(config).eval()
    fixture={}
    for arm in ("pretrained","kam","dot"):
        state=TinyCpuStack(model,arm)
        try:
            reader=Decoder(torch,model,state,nullcontext)
            fixture[arm]=audit(torch,reader,build(torch,full_fixture_rows(505893),64,0,"cpu"))
        finally:
            state.close()
    assert all(item["eight_modes_passed"] and item["exact_legacy_diagonals_and_controls"] for item in fixture.values())
    print(write(path,{"passed":True,"native_opened":False,"tiny_cpu":fixture}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    main(parser.parse_args().output)
