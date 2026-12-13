import torch as t
from residual import install
from train import make
t.set_num_threads(1)
for arch in ['dot','radial']:
    result={}
    for mode in ['ss','cc','sc','cs']:
        net=make(192,arch,49941,'cpu').double()
        install(net,mode)
        b=net.body[0]
        b.scale.data.fill_(-.6)
        x=t.randn(3,41,192,dtype=t.double,requires_grad=True)
        saved=[]
        b.out.register_forward_pre_hook(lambda _,args:saved.append(args[0]))
        y=b(x)
        u=t.randn_like(y)
        g=t.autograd.grad(saved[0],(x,b.qkv.weight,b.norm.weight,b.scale),u)
        result[mode]=(y.detach(),saved[0].detach(),g)
    assert not t.equal(result['ss'][1],result['cc'][1])
    for mode,(y,h,g) in result.items():
        assert t.equal(y,result[mode[0]*2][0])
        assert t.equal(h,result[mode[0]*2][1])
        for grad,ref in zip(g,result[mode[1]*2][2]):
            assert t.equal(grad,ref)
    print(arch,'all four forward maps and local gradients exactly matched direct controls')
