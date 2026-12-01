"""Test exactly where the reduction normalizer enters the balanced zero gradient."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import torch
from torch.nn.functional import softplus


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(reference, output):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    lock = json.loads((root / 'lock.json').read_bytes())
    assert digest(reference) == lock['prior_source_sha256']
    assert digest(root/'protocol.json') == lock['protocol_sha256'] and digest(Path(__file__)) == lock['runner_sha256']
    prior = runpy.run_path(str(reference))
    rows = []
    for seed in prior['SEEDS']:
        x_full,y_full = prior['gen'](seed+95000,48,.65)
        w64,v64 = prior['start'](seed,'random',0.)
        for n in (1,3,5,8,12,16,21,32):
            for dtype in (torch.float32, torch.float64):
                x,y = [t[:n].to(dtype) for t in (x_full,y_full)]
                w,v = [t.detach().to(dtype).requires_grad_() for t in (w64,v64)]
                values = softplus(-prior['scores'](x,w,v)*y)
                mean = torch.autograd.grad(values.mean(), (w,v), retain_graph=True)
                summed = [gradient / values.numel() for gradient in torch.autograd.grad(values.sum(), (w,v))]
                rows.append({'seed':seed,'quartets':n,'dtype':str(dtype),
                             'mean_dW_max':float(mean[0].abs().max()), 'sum_then_divide_dW_max':float(summed[0].abs().max()),
                             'readout_gradient_both_exactly_zero':int(torch.count_nonzero(mean[1]))==0
                                                                 and int(torch.count_nonzero(summed[1]))==0})
    result = {'name':lock['name'],'lock_sha256':digest(root/'lock.json'),'scope_generated_only':True,'rows':rows,
              'mean_nonzero_cells':sum(row['mean_dW_max']>0 for row in rows),
              'sum_then_divide_nonzero_cells':sum(row['sum_then_divide_dW_max']>0 for row in rows),
              'first_readout_always_exact':all(row['readout_gradient_both_exactly_zero'] for row in rows)}
    with output.open('x') as handle:
        json.dump(result,handle,indent=2,sort_keys=True)
        handle.write('\n')
    print(json.dumps({name:value for name,value in result.items() if name!='rows'}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('reference','output'):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    main(args.reference,args.output)
