"""Invented BF16 reader and genuine published adapter commissioning on CPU."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch

import torch
from torch import nn

import native_rank_commission as commission

commission.verify_imports()
from kam_live_token_factorial import LiveTokenAdapter
from kam_pretrained_adapters import WIDTH
from route_control import ROUTES, fixed_route_write
from same_rank_core import _parent_basis, scalar_sgd_step


class Block(nn.Module):
    def __init__(self, width, use_tuple):
        super().__init__()
        self.lin = nn.Linear(width,width,bias=False)
        self.use_tuple = use_tuple
        self.sentinel = object()

    def forward(self,hidden):
        changed = hidden + self.lin(hidden).tanh()
        return (changed,self.sentinel) if self.use_tuple else changed


class Decoder(nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.tokens = nn.Embedding(vocab,width)
        self.layers = nn.ModuleList(Block(width,index==1) for index in range(4))

    def forward(self,input_ids,attention_mask,position_ids,past_key_values,use_cache):
        assert past_key_values is None and use_cache is False and bool(attention_mask.all())
        assert position_ids.shape == input_ids.shape and int(position_ids[0,-1]) == input_ids.shape[1]-1
        hidden = self.tokens(input_ids)
        for layer in self.layers:
            out = layer(hidden)
            if isinstance(out,tuple):
                hidden,sentinel = out
                assert sentinel is layer.sentinel
            else:
                hidden = out
        return SimpleNamespace(last_hidden_state=hidden,past_key_values=None)


class Reader(nn.Module):
    def __init__(self,width,vocab):
        super().__init__()
        self.model = Decoder(width,vocab)
        self.lm_head = nn.Linear(width,vocab,bias=False)
        self.config = SimpleNamespace(vocab_size=vocab)


def native_cpu():
    return torch.autocast("cpu",dtype=torch.bfloat16)


class TestCommission(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91509)
        width = 2*WIDTH
        self.reader = Reader(width,192).bfloat16().requires_grad_(False).eval()
        self.site = self.reader.model.layers[1]
        self.adapter = LiveTokenAdapter(width,"top4-silu",seed=41).requires_grad_(False).eval()
        with torch.no_grad():
            self.adapter.up.weight.copy_(torch.randn_like(self.adapter.up.weight)/13)
            self.adapter.query_out.weight.copy_(torch.randn_like(self.adapter.query_out.weight)/13)
        self.basis,_ = _parent_basis(self.adapter.up.weight.bfloat16().double())

    def trial(self,route,width,steps,optimizer=scalar_sgd_step):
        prompt,target = commission.generated_tokens(width,self.reader.config.vocab_size,1,"cpu")
        return commission.route_trial(self.reader,self.site,self.adapter,self.basis,route,prompt,target,steps,
                    fixed_route_write=fixed_route_write,scalar_sgd_step=optimizer,mixed_precision=native_cpu)

    def test_small_route_parity_and_exclusive_finite_training(self):
        baseline = commission.tensor_state(self.reader)
        before = commission.tensor_state(self.adapter)
        all_trials = [self.trial(route,width,steps) for route in ROUTES for width,steps in ((32,1),(64,2))]
        self.assertEqual(len(all_trials),6)
        self.assertTrue(all(x["zero_coefficient_stock_up_words_exact"] for x in all_trials))
        self.assertTrue(all(x["zero_coefficient_stock_final_vocab_words_exact"] for x in all_trials))
        self.assertTrue(all(x["final_bf16_weight_words_different_from_stock"] > 0 for x in all_trials))
        self.assertTrue(any(x["native_final_vocab_words_changed"] for x in all_trials))
        self.assertTrue(all(step["gradient_frobenius"] > 0 for row in all_trials for step in row["steps"]))
        self.assertEqual({x["coefficient_count"] for x in all_trials},{WIDTH*WIDTH})
        self.assertTrue(all(p.grad is None for p in self.reader.parameters()))
        self.assertEqual(commission.tensor_state(self.reader),baseline)
        self.assertEqual(commission.tensor_state(self.adapter),before)
        self.assertFalse(self.site._forward_hooks)

    def test_detects_an_illicit_frozen_write(self):
        def mutate(module,*,rate,max_grad_norm):
            with torch.no_grad():
                self.reader.lm_head.weight.add_(1.)
            return scalar_sgd_step(module,rate=rate,max_grad_norm=max_grad_norm)

        with self.assertRaisesRegex(ValueError,"frozen parameter or buffer changed"):
            self.trial("top4-silu",32,1,optimizer=mutate)
        self.assertFalse(self.site._forward_hooks)

    def test_the_old_archive_loader_selects_only_the_registered_block(self):
        import live_operator_shape as old

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory/"model-sha256.txt").write_text("Invented fingerprints for generated fixtures only.\n")
            native = SimpleNamespace(MODEL_ID="generated",MODEL_REVISION="generated",
                                     REFERENCE_PRECISION={"gpu":"fixture","torch":"fixture","cuda":"fixture"})
            identity = {"model":native.MODEL_ID,"revision":native.MODEL_REVISION,
                "model_fingerprints":(directory/"model-sha256.txt").read_text(),
                **native.REFERENCE_PRECISION}
            source = LiveTokenAdapter(4096,"top4-silu",seed=41).eval()
            with torch.no_grad():
                source.up.weight.copy_(torch.randn_like(source.up.weight)/100)
            raw = {f"{index}.{name}":tensor for index in range(4) for name,tensor in source.state_dict().items()}
            raw["0.up.weight"] = raw["0.up.weight"] * 0.
            raw["2.up.weight"] = raw["2.up.weight"] * 0.
            raw["3.up.weight"] = raw["3.up.weight"] * 0.
            checkpoint = directory/f"adapter-{commission.SEED}-{commission.ARM}-{commission.AGE}.pt"
            torch.save({"identity":identity,"step":commission.AGE,"adapter":raw},checkpoint)
            expected = {"checkpoints":{str(commission.AGE):sha256(checkpoint.read_bytes()).hexdigest()},
                        "training_receipt_sha256":"0"*64}
            with patch.object(old,"registered_fits",side_effect=lambda *_: iter(((commission.SEED,{commission.ARM:(identity,expected)}),))):
                admitted, basis, receipt = commission.load_archive(directory,directory/"unused-fake-authority.json",directory,native)
                self.assertTrue(commission.same_words(admitted.up.weight,raw["1.up.weight"]))
                self.assertEqual(basis.shape,(4096,64))
                self.assertEqual(receipt["one_based_block"],16)
                checkpoint.write_bytes(checkpoint.read_bytes()+b"fixture tamper")
                with self.assertRaisesRegex(ValueError,"registered bytes"):
                    commission.load_archive(directory,directory/"unused-fake-authority.json",directory,native)

    def test_inference_tensors_get_rejected_and_repeated_inputs_agree(self):
        with torch.inference_mode():
            invalid = nn.Linear(3,3).eval()
        with self.assertRaisesRegex(ValueError,"inference tensor"):
            commission.module_version(invalid)
        one = commission.generated_tokens(64,192,1,"cpu")
        two = commission.generated_tokens(64,192,1,"cpu")
        self.assertTrue(all(commission.same_words(a,b) for a,b in zip(one,two,strict=True)))


if __name__ == "__main__":
    main()
