import torch

from kam.transformer.layers import SinusoidalPosition
from kam.transformer.positional_controls import RotaryCausalAttention, TranslatedSinusoid


def test_translated_sinusoid_matches_reference_at_zero():
    torch.manual_seed(41)
    x=torch.randn(2,12,16)
    assert torch.equal(TranslatedSinusoid(16)(x),SinusoidalPosition(12,16)(x))


def test_rotary_common_shift_and_future_mask():
    torch.manual_seed(61)
    code=RotaryCausalAttention(torch.nn.MultiheadAttention(48,4,batch_first=True)).eval()
    x=torch.randn(2,16,48)
    causal=torch.ones(16,16,dtype=torch.bool).triu(1)
    with torch.no_grad():
        base,_=code(x,x,x,attn_mask=causal)
        code.offset=128
        shifted,_=code(x,x,x,attn_mask=causal)
        torch.testing.assert_close(base,shifted,rtol=0,atol=2e-6)
        altered=x.clone()
        altered[:,8:]=0.
        edited,_=code(altered,altered,altered,attn_mask=causal)
        torch.testing.assert_close(shifted[:,:8],edited[:,:8],rtol=0,atol=2e-6)
