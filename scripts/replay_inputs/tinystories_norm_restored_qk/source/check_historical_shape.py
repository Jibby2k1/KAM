"""Verify the bank-free historical architecture and its four fresh identical parameter maps."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

from context_qk import CELLS, install


HISTORY={
    'kam/transformer/decoder.py':'4977627166598adbed6de741a03c9c1461d379f07be4f7f2d96deea42ca8b8bc',
    'kam/transformer/baselines.py':'c6be66d392ecd3623a32825a78ef80824924668b01c3d0a25348724ba9ed3961',
    'kam/phase6/overnight_runner.py':'f7da84ac6eca52cca97ccc6c07032b96a65befe73a8b471ed6f5459c5f838135',
}


def run(history):
    import torch
    for path,pin in HISTORY.items():
        with (history/path).open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==pin
    sys.path.insert(0,str(history.resolve()))
    from kam.phase6 import overnight_runner
    assert Path(overnight_runner.__file__).resolve().is_relative_to(history.resolve())
    torch.manual_seed(229071)
    torch.set_num_threads(1)
    net,_=overnight_runner.build_baseline('T-WIDE',scale='10M',vocab_size=256,max_seq_len=128,
                num_supports=1024,top_k=4,seed=229071,target_parameters=10_000_000)
    config=net.config
    assert not net.memory_layers and (config.d_model,config.n_heads,config.n_layers,config.d_ff)==(384,8,3,2304)
    assert sum(p.numel() for p in net.parameters())==10_000_128
    signatures={}
    with torch.inference_mode():
        data=torch.arange(16,dtype=torch.long).reshape(1,16)
        for cell in CELLS:
            current=install(deepcopy(net),cell)
            assert sum(p.numel() for p in current.parameters() if p.requires_grad)==10_000_128
            hh=sha256()
            for n,p in current.state_dict().items():
                hh.update(n.encode()+b'\0'+p.cpu().contiguous().numpy().tobytes())
            y=current(data)
            assert y.shape==(1,16,256) and torch.isfinite(y).all()
            signatures[cell]=hh.hexdigest()
    assert len(set(signatures.values()))==1
    return {'passed':True,'historical_source_sha256':HISTORY,'bank_free':True,'configuration':config.to_dict(),
            'parameter_count_every_cell':10_000_128,'same_fresh_initial_tensor_sha256':signatures['identity'],
            'finite_1x16x256_generated_forward_all_four':True,'native_corpus_or_checkpoint_opened':False,
            'torch_version':torch.__version__}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with args.output.open('x') as f:
        json.dump(run(args.history),f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
