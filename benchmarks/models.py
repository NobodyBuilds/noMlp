"""Adapters for the same FP32 mini-batch, with explicit host transfer boundaries."""
import ctypes as C
import os

import numpy as np
import torch
from torch import nn
from build import ROOT

LR = .001
EPS = 1e-6
SEED = 1729
sync = torch.cuda.synchronize


def dataset(shape, batch, uniform):
    gen = np.random.default_rng(SEED)
    params = []
    for n, m in zip(shape, shape[1:]):
        params.extend([(gen.standard_normal((m,n))/np.sqrt(n)).astype('f'),
                       np.zeros(m,'f') if uniform else gen.uniform(-.1,.1,m).astype('f')])
    x = gen.standard_normal((batch,shape[0]),dtype='f')
    y = gen.standard_normal((batch,shape[-1]),dtype='f') * .25
    return params,x,y


def reference(data):
    # Independent double-precision loss differentiation and analytical first update.
    params,x,y = data
    p = [torch.tensor(a,device='cuda',dtype=torch.float64,requires_grad=True) for a in params]
    inp = torch.tensor(x,device='cuda',dtype=torch.float64,requires_grad=True)
    z = inp
    for i in range(0,len(p),2):
        z = (z.tanh() if i else z) @ p[i].T + p[i+1]
    loss = (z-torch.as_tensor(y,device='cuda')).square().sum()/(2*len(x))
    loss.backward()
    return dict(output=z.detach().cpu().numpy(), input=inp.grad.cpu().numpy(),
                grad=[v.grad.cpu().numpy() for v in p])


def diff(arrays, expected, atol, rtol):
    worst = ratio = 0.
    for a,b in zip(arrays,expected,strict=True):
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('shape mismatch or nonfinite result')
        # Chunk large matrices to bound the temporary RAM footprint.
        for start in range(0,a.shape[0],512):
            sl = slice(start,start+512)
            err = np.abs(a[sl]-b[sl])
            worst=max(worst,float(err.max()))
            ratio=max(ratio,float((err/(atol+rtol*np.abs(b[sl]))).max()))
    return dict(max_abs=worst,tolerance_ratio=ratio,passed=ratio<=1)


def validate(model, data, truth, optimizer, checks):
    params,x,y=data
    model.zero()
    model.infer()
    fp16=optimizer=='FP16'
    checks['inference']=diff([model.output()],[truth['output']],
                            .01 if fp16 else 3e-5, .01 if fp16 else 2e-4)
    if optimizer in ('none','FP16'):
        return
    model.forward()
    checks['forward']=diff([model.output()],[truth['output']],3e-5,2e-4)
    model.backward()
    dx,grads=model.gradients()
    checks['input']=diff([dx],[truth['input']],3e-6,5e-4)
    for j,key in enumerate(('weights','biases')):
        checks[key]=diff(grads[j::2],truth['grad'][j::2],3e-6,5e-4)
    model.step()
    updates=[a-b for a,b in zip(model.parameters(),params)]
    expected=[-LR*g/(np.abs(g)+EPS) if optimizer=='Adam' else -LR*g for g in truth['grad']]
    checks['update']=diff(updates,expected,2e-5 if optimizer=='Adam' else 2e-7,5e-4)


def library(key):
    dll=C.CDLL(str(ROOT/'build'/(key+'.dll' if os.name=='nt' else 'lib'+key+'.so')))
    dll.last_error.restype=C.c_char_p
    dll.bytes_allocated.restype=C.c_size_t
    dll.transfer.argtypes=[C.c_int,C.c_int,C.c_void_p,C.c_int,C.c_int]
    return dll


class Native:
    def __init__(self,key,shape,batch):
        self.key=key
        self.dll=library(key)
        self.shape=shape
        self.check(self.dll.setup((C.c_int*len(shape))(*shape),len(shape),batch))
        self.allocated=self.dll.bytes_allocated()
        self.peak=self.allocated+(4*batch*shape[0] if key=='dual' else 0)

    def check(self,code):
        if code:
            raise RuntimeError(self.dll.last_error().decode())

    def run(self,n):
        self.check(self.dll.run(n))

    def copy(self,k,a,layer=0,upload=False):
        assert a.flags.c_contiguous and a.dtype==np.float32
        self.check(self.dll.transfer(k,layer,a.ctypes.data,a.size,upload))
        return a

    def load(self,data):
        params,self.x,self.y=data
        self.out=np.empty_like(self.y)
        if self.key=='native':
            self.check(self.dll.reset_batch(len(self.x)))
        self.shapes=[]
        for i,a in enumerate(params):
            if self.key=='native' and i%2==0:
                a=np.ascontiguousarray(a.T)
            self.copy(4+i%2,a,i//2,True)
            self.shapes.append(a.shape)
        self.run(5)
        self.upload(False if self.key=='dual' else True)

    def upload(self,training):
        self.copy(0,self.x,upload=True)
        if training:
            self.copy(1,self.y,upload=True)

    def read(self,start):
        for i,s in enumerate(self.shapes):
            a=self.copy(start+i%2,np.empty(s,'f'),i//2)
            yield a.T if self.key=='native' and not i%2 else a

    def parameters(self): return list(self.read(4))
    def gradients(self):
        scale=len(self.x) if self.key=='native' else 1
        return self.copy(3,np.empty_like(self.x))/len(self.x), [a/scale for a in self.read(6)]
    def output(self): return self.copy(2,self.out)
    def forward(self): self.run(0)
    infer=forward
    def backward(self): self.run(1)
    def step(self): self.run(2)
    def train(self): self.run(3)
    def zero(self): self.run(4)
    def close(self): self.run(6)


class Torch:
    def __init__(self,shape,batch,opt):
        layers=[]
        for n,m in zip(shape,shape[1:]):
            if layers:
                layers.append(nn.Tanh())
            layers.append(nn.Linear(n,m,device='cuda'))
        self.net=nn.Sequential(*layers)
        self.params=list(self.net.parameters())
        self.opt=(torch.optim.Adam(self.params,lr=LR,eps=EPS,fused=True) if opt=='Adam'
                  else torch.optim.SGD(self.params,lr=LR,fused=True))
        self.x=torch.empty(batch,shape[0],device='cuda',requires_grad=True)
        self.y=torch.empty(batch,shape[-1],device='cuda')

    @torch.no_grad()
    def load(self,data):
        p,x,y=data
        self.hx,self.hy=torch.from_numpy(x),torch.from_numpy(y)
        self.out=torch.empty_like(self.hy)
        for v,a in zip(self.params,p):
            v.copy_(torch.from_numpy(a))
        self.upload(True)
        self.opt.state.clear()

    @torch.no_grad()
    def upload(self,training):
        self.x.copy_(self.hx)
        if training:
            self.y.copy_(self.hy)

    def parameters(self): return [v.detach().cpu().numpy() for v in self.params]
    def gradients(self): return self.x.grad.cpu().numpy(), [v.grad.cpu().numpy() for v in self.params]
    def output(self): return self.out.copy_(self.z.detach()).numpy()
    def zero(self):
        self.opt.zero_grad(set_to_none=True)
        self.x.grad=None
    @torch.no_grad()
    def infer(self): self.forward()
    def forward(self): self.z=self.net(self.x)
    def backward(self):
        self.z.backward((self.z.detach()-self.y)/len(self.x))
    def step(self): self.opt.step()
    def train(self):
        self.zero()
        self.forward()
        self.backward()
        self.step()
    def close(self): pass


class Fused:
    """Optional bias-free FP16 inference. No automatic batch padding."""
    def __init__(self,shape,batch):
        import tinycudann as tcnn
        self.net=tcnn.Network(shape[0],shape[-1],dict(otype='FullyFusedMLP',
            activation='Tanh',output_activation='None',n_neurons=shape[1],
            n_hidden_layers=len(shape)-2)).cuda()
        self.x=torch.empty(batch,shape[0],device='cuda')

    @torch.no_grad()
    def load(self,data):
        p,x,y=data
        w=torch.from_numpy(np.concatenate([a.ravel() for a in p[::2]]))
        if self.net.params.numel()!=len(w) or any(a.any() for a in p[1::2]):
            raise ValueError('incompatible parameter layout or bias')
        self.net.params.copy_(w)
        self.hx=torch.from_numpy(x)
        self.out=torch.empty_like(torch.from_numpy(y))
        self.upload(False)
    def upload(self,training): self.x.copy_(self.hx)
    def zero(self): pass
    @torch.no_grad()
    def infer(self):
        self.z=self.net(self.x)
        if self.z.dtype!=torch.float16:
            raise RuntimeError('expected FP16 output')
    def output(self): return self.out.copy_(self.z).numpy()
    def close(self): pass
