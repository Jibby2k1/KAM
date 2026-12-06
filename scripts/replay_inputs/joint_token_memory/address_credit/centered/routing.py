"""Change candidate selection and its score prior independently in a frozen cache."""
import torch
from torch.nn import functional as F

from complement_model import HISTORY, MixedCache
from prepare import TARGETS, WINDOW


class CenteredCache(MixedCache):
    def __init__(self, width, direction, slope, center_rating):
        super().__init__(width, basis=len(direction))
        self.register_buffer("center", direction.detach().float().clone(), persistent=False)
        self.slope = float(slope)
        self.center_rating = center_rating

    def geometric(self, raw, embed, states, bank, arm):
        if not self.slope:
            return super().geometric(raw, embed, states, bank, arm)
        assert arm == "dot"
        current = torch.arange(WINDOW-TARGETS, WINDOW, device=raw.device)[None,:,None]
        positions = torch.arange(1, WINDOW-1, device=raw.device)
        age = current-positions
        near, far = (age>0)&(age<=128), age>128
        prefix = F.pad(embed(raw[:,:-1]).float().cumsum(1), (0,0,1,0))
        earlier = (positions-HISTORY).clamp_min(0)
        mean = (prefix[:,positions]-prefix[:,earlier])/(positions-earlier).float()[:,None]
        unit_key = F.normalize(self.key(mean).float(),dim=-1)
        query = F.normalize(self.query(states).float(),dim=-1)
        keys = unit_key.transpose(1,2)
        dot = torch.bmm(query,keys).float()
        common = torch.bmm(self.center.expand(len(raw),1,-1),keys).float()
        centered = dot-self.slope*common
        index = torch.cat((centered.masked_fill(~near,-torch.inf).topk(16,-1).indices,
                           centered.masked_fill(~far,-torch.inf).topk(8,-1).indices),-1)
        loc = index+1
        val = raw[torch.arange(len(raw),device=raw.device)[:,None,None],loc]
        lex,depth = bank.unbind(-1)
        dep = torch.zeros_like(dot)
        dep.scatter_add_(-1,(lex-1).clamp_min(0),depth.float()*(depth>0))
        rating = centered if self.center_rating else dot
        return val,(current-loc).float().log2()/10,dep.gather(-1,index)/8,10*rating.gather(-1,index),loc


@torch.inference_mode()
def query_direction(net, tokens, count=4):
    """Estimate the common direction from prefix-visible queries only."""
    total = 0
    num = 0
    device = tokens.device.type
    for i in range(0,len(tokens),count):
        raw = tokens[i:i+count].long()
        with torch.autocast(device,dtype=torch.bfloat16):
            sequence = net.embed(raw[:,-257:-1])+net.position[WINDOW-257:WINDOW-1]
            states = net.norm(net.decoder(sequence)[:,-TARGETS:])
            z = F.normalize(net.memory.query(states).float(),dim=-1)
        total = total+z.double().sum((0,1))
        num += z.shape[0]*z.shape[1]
    return (total/num).float()
