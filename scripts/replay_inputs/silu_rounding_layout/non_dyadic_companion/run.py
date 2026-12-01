"""Compare rounding at an exact balanced stationary point across tensor layouts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import torch
from torch.nn.functional import softplus

WIDTHS = (3,5,6,7,9,10,11,13,15,24,28)
ORDERS = ((0,1,2,3),(0,3,1,2))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(prior_path, group_path, output):
    torch.set_num_threads(1)
    repo = Path(__file__).resolve().parent
    lock = json.loads((repo/'lock.json').read_bytes())
    for key, path in (('prior',prior_path),('group',group_path),('protocol',repo/'protocol.json'),('script',Path(__file__))):
        assert digest(path)==lock['sources'][key]
    prior = runpy.run_path(str(prior_path))
    grouped = runpy.run_path(str(group_path))['grouped_gradients']
    cells = []
    for seed in prior['SEEDS']:
        data, target = prior['gen'](seed+60500,48,.65)
        w64, v64 = prior['start'](seed,'random',0.)
        for qty in WIDTHS:
            for column in ORDERS:
                for dtype in (torch.float32,torch.float64):
                    w, v = [x.detach().to(dtype).requires_grad_() for x in (w64,v64)]
                    x, y = [a[:qty,column].to(dtype) for a in (data,target)]
                    stock = torch.autograd.grad(softplus(-prior['scores'](x,w,v)*y).mean(),(w,v))
                    control = grouped(x,y,w,v)
                    assert all(torch.count_nonzero(component)==0 for component in control)
                    assert torch.count_nonzero(stock[1])==0
                    cells.append({'seed':seed,'quartet_count':qty,'canonical_view_order':column==ORDERS[0],
                                  'dtype':str(dtype),'native_nonzero_weights':int(torch.count_nonzero(stock[0])),
                                  'stock_absolute_max_gradient':float(stock[0].abs().max()),'grouped_exact':True})
    scopes={}
    for dtype in ('torch.float32','torch.float64'):
        for canonical in (True,False):
            subset=[r for r in cells if r['dtype']==dtype and r['canonical_view_order']==canonical]
            scopes[dtype+('_canonical' if canonical else '_reordered')]={'cells':len(subset),'native_nonzero_cells':sum(r['native_nonzero_weights']>0 for r in subset),'native_maximum':max(r['stock_absolute_max_gradient'] for r in subset)}
    result={'protocol':lock['protocol'],'lock_sha256':digest(repo/'lock.json'),'groups':scopes,'cells':cells,
            'generated_only':True,'torch_version':str(torch.__version__)}
    with output.open('x') as out:
        json.dump(result,out,indent=2,sort_keys=True)
        out.write('\n')
    print(json.dumps(scopes))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('prior','group','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.prior,args.group,args.output)
