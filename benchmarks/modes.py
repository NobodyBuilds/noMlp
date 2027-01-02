"""Supplementary, matched execution-mode experiments. Retains the original sweep."""
import argparse
import ctypes as C
import gc
import json
import os
import random
import time

from run import RESULTS, NETWORKS, BATCHES, SEED, hardware, save
from build import ROOT
from build_modes import compile_mode
from measure import Monitor, trials, converge
from models import Native, Torch, dataset, reference, validate, sync
import numpy as np
import torch


class Cpp(Native):
    def __init__(self,shape,batch):
        super().__init__('libtorch',shape,batch)

    def infer(self):
        self.run(7)

    def gradients(self):
        return self.copy(3,np.empty_like(self.x)), list(self.read(6))


class Compiled(Torch):
    def __init__(self,shape,batch):
        super().__init__(shape,batch,'Adam')
        self.net=torch.compile(self.net,backend='cudagraphs',fullgraph=True,dynamic=False)

    def forward(self):
        torch.compiler.cudagraph_mark_step_begin()
        self.z=self.net(self.x)


class Half:
    """Both paths take resident, identically quantized half inputs and dense weights."""
    def __init__(self,shape,batch,fused):
        assert shape in (NETWORKS['Uniform64'],NETWORKS['Uniform128']) and batch%256==0
        self.width=shape[1]
        self.batch=batch
        self.x=torch.empty(batch,16,device='cuda',dtype=torch.half)
        self.z=torch.empty_like(self.x)
        self.out=torch.empty(batch,16,dtype=torch.half)
        self.fused=fused
        if fused:
            lib=C.CDLL(str(ROOT/'build'/('tcnn.dll' if os.name=='nt' else 'libtcnn.so')))
            self.call=lib.infer
            self.call.argtypes=[C.c_void_p]*3+[C.c_uint]*2

    def load(self,data):
        p,x,y=data
        assert all(not a.any() for a in p[1::2])
        self.hx=torch.from_numpy(x.astype('e'))
        self.upload(False)
        if self.fused:
            self.weights=torch.cat([torch.tensor(a,device='cuda',dtype=torch.half).flatten() for a in p[::2]])
            self.args=(self.x.data_ptr(),self.weights.data_ptr(),self.z.data_ptr(),self.width,self.batch)
        else:
            self.weights=[torch.tensor(a,device='cuda',dtype=torch.half) for a in p[::2]]

    def infer(self):
        if self.fused:
            status=self.call(*self.args)
            if status:
                raise RuntimeError(f'FullyFusedMLP returned {status}')
        else:
            z=self.x
            for i,w in enumerate(self.weights):
                z=torch.nn.functional.linear(z.tanh() if i else z,w)
            self.z=z

    def zero(self): pass
    def close(self): pass
    def upload(self,training): self.x.copy_(self.hx)
    def output(self): return self.out.copy_(self.z).numpy()


def memory_fields(row):
    # CUDA Graph capture can release the workspace used to establish the baseline.
    # Keep the raw counter changes as diagnostics only, including negative values.
    if row['key']=='graphs' and 'allocated' in row:
        row['allocator_deltas_unreliable']={k:row.pop(k) for k in ('allocated','peak')}


def evaluate(row,data,truth,monitor):
    key,shape,batch=row['key'],row['shape'],row['batch']
    training=row['optimizer']=='Adam'
    sync()
    base=torch.cuda.memory_allocated()
    t=time.perf_counter()
    if key=='cpp':
        model=Cpp(shape,batch)
    elif key=='graphs':
        model=Compiled(shape,batch)
    else:
        model=Half(shape,batch,key=='fused')
    try:
        sync()
        row['init_ms']=(time.perf_counter()-t)*1000
        if key=='graphs':
            model.load(data)
            for _ in range(4):
                model.infer()
                model.train()
            sync()
        model.load(data)
        checks=row['checks']={}
        validate(model,data,truth,row['optimizer'],checks)
        failed=[k for k,c in checks.items() if not c['passed']]
        if failed:
            row.update(status='failed',reason='checks: '+', '.join(failed))
            return
        if training and batch==256:
            row['loss']=converge(model,data)
        model.load(data)
        torch.cuda.reset_peak_memory_stats()
        slow=batch*row['weights']>250_000_000 or row['network']=='Large'
        times=trials(model,training,slow)
        model.infer()
        if not np.isfinite(model.output()).all():
            raise ValueError('nonfinite result')
        row.update(allocated=torch.cuda.memory_allocated()-base,
                   peak=torch.cuda.max_memory_allocated()-base,ms=times,
                   util=monitor.probe(model),status='passed')
        memory_fields(row)
    finally:
        model.close()


def execute(args):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(SEED)
    meta=hardware()
    errors={}
    if not args.no_build:
        for key,target in [('cpp','libtorch'),('fused','tcnn')]:
            try:
                compile_mode(target,meta['architecture'])
            except Exception as exc:
                errors[key]=str(exc)
    monitor=Monitor()
    path=RESULTS/('modes-smoke.json' if args.smoke else 'modes.json')
    doc=dict(hardware=meta,rows=[],backend='torch.compile / cudagraphs',build_failures=errors)
    if args.resume and path.exists():
        doc=json.loads(path.read_text())
        for k in ('gpu','driver','torch','pins','nomlp','core_changes'):
            assert meta[k]==doc['hardware'][k]
    rng=random.Random(SEED)
    for name,shape in NETWORKS.items():
        if args.smoke and name!='Uniform64':
            continue
        uniform=name.startswith('Uniform')
        for b in ([256] if args.smoke else BATCHES):
            modes=['cpp','graphs'] if b in (1,256,4096) else []
            if uniform and b%256==0:
                modes.extend(['fused','half'])
            rng.shuffle(modes)
            for key in modes:
                if any((r['network'],r['batch'],r['key'])==(name,b,key) for r in doc['rows']):
                    continue
                print(name,b,key,flush=True)
                half=key in ('fused','half')
                weights=sum(a*c for a,c in zip(shape,shape[1:]))
                row=dict(network=name,batch=b,key=key,shape=shape,weights=weights,
                         parameters=weights+(0 if half else sum(shape[1:])),
                         optimizer='FP16' if half else 'Adam')
                if key in errors:
                    row.update(status='unavailable',reason=errors[key])
                else:
                    try:
                        if key=='graphs':
                            torch._dynamo.reset()
                        gc.collect()
                        torch.cuda.empty_cache()
                        data=dataset(shape,b,uniform)
                        if half:
                            p,x,y=data
                            data=([a.astype('e').astype('f') for a in p],x.astype('e').astype('f'),y)
                        truth=reference(data)
                        torch.cuda.empty_cache()
                        evaluate(row,data,truth,monitor)
                        del data,truth
                    except Exception as exc:
                        row.update(status='oom' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'failed',
                                   reason=str(exc).replace(str(ROOT),'.')[:500])
                print(row['status'],row.get('reason',''),flush=True)
                doc['rows'].append(row)
                save(path,doc)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('--no-build','--smoke','--resume'):
        parser.add_argument(option,action='store_true')
    execute(parser.parse_args())
