import ctypes as C
import os
import statistics
import time

import numpy as np
import torch
from models import sync, Native, Torch, Fused, validate, library

clock=time.perf_counter


class Monitor:
    """Poll the driver outside the latency trials. WDDM reports whole-device utilization."""
    def __init__(self):
        self.handle=C.c_void_p()
        try:
            self.nv=C.CDLL('nvml.dll' if os.name=='nt' else 'libnvidia-ml.so.1')
            if self.nv.nvmlInit_v2() or self.nv.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.handle)):
                self.nv=None
        except OSError:
            self.nv=None

    def read(self):
        rates=(C.c_uint*2)()
        if self.nv and self.nv.nvmlDeviceGetUtilizationRates(self.handle,C.byref(rates))==0:
            return rates[0]

    def probe(self,model):
        # A separate sustained inference window avoids biasing the latency distribution.
        samples=[]
        sync()
        t0=clock()
        cpu=time.process_time()
        t=t0
        n=0
        while t-t0<.45:
            for _ in range(8):
                model.infer()
            sync()
            n+=8
            t=clock()
            if t-t0>=.2 and (not samples or t-samples[-1][0]>.045):
                rate=self.read()
                if rate is not None:
                    samples.append((t,rate))
        return dict(cpu_pct=100*(time.process_time()-cpu)/(t-t0)/(os.cpu_count() or 1),
                    gpu_pct=statistics.mean(r for _,r in samples) if samples else None,
                    gpu_samples=[r for _,r in samples],seconds=t-t0,iterations=n)


def launch():
    dll=library('native')
    dll.empty_launches(100)
    sync()
    result=[]
    for _ in range(15):
        t=clock()
        dll.empty_launches(256)
        wall=clock()
        sync()
        result.append(dict(submit_us=(wall-t)*1e6/256,drained_us=(clock()-t)*1e6/256))
    return result


def trials(model,training,slow):
    warm,reps=(5,11) if slow else (12,31)
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    sync()
    result={}
    jobs=[('inference',model.infer)]
    if training:
        jobs.extend([('train',model.train),('forward',model.forward),
                     ('backward',model.backward),('step',model.step)])
    for name,op in jobs:
        samples=[]
        for i in range(warm+reps):
            if name in ('backward','step'):
                model.zero()
                model.forward()
                if name=='step':
                    model.backward()
            sync()
            start.record()
            op()
            end.record()
            end.synchronize()
            if i>=warm:
                samples.append(start.elapsed_time(end))
        result[name]=samples
    for name,op in jobs[:2]:
        samples=[]
        for i in range(warm+reps):
            sync()
            t=clock()
            model.upload(name=='train')
            op()
            model.output()
            sync()
            if i>=warm:
                samples.append((clock()-t)*1000)
        result[name+'_e2e']=samples
    # Short bursts measure steady state separately from single-call latency.
    if not slow:
        for name,op in jobs[:2]:
            samples=[]
            for _ in range(11):
                sync()
                start.record()
                for _ in range(8):
                    op()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end)/8)
            result[name+'_burst']=samples
    return result


def converge(model,data):
    model.load(data)
    sync()
    elapsed=0
    trace=[]
    for i in range(51):
        model.infer()
        residual=model.output().astype('d')-data[2]
        trace.append((i,elapsed,float((residual**2).sum()/(2*len(residual)))))
        if i<50:
            t=clock()
            model.train()
            sync()
            elapsed+=(clock()-t)*1000
    return trace


def evaluate(row,data,truth,monitor,cache):
    key,opt,batch,shape=row['key'],row['optimizer'],row['batch'],row['shape']
    model=None
    reuse=key=='native' and row['network']=='Large'
    training=opt in ('Adam','SGD')
    try:
        sync()
        base=torch.cuda.memory_allocated()
        capacity=8192 if reuse else batch
        row['capacity']=capacity
        if reuse and cache:
            model=cache[0]
        else:
            t=clock()
            if key=='torch':
                model=Torch(shape,batch,opt)
            elif key=='tcnn':
                model=Fused(shape,batch)
            else:
                model=Native(key,shape,capacity)
            sync()
            row['init_ms']=(clock()-t)*1000
            if reuse:
                cache.append(model)
        model.load(data)
        checks=row['checks']={}
        validate(model,data,truth,opt,checks)
        if not all(c['passed'] for c in checks.values()):
            row.update(status='failed',reason='checks: '+', '.join(k for k,c in checks.items() if not c['passed']))
            return
        model.load(data)
        if training and batch==256:
            row['loss']=converge(model,data)
            model.load(data)
        torch.cuda.reset_peak_memory_stats()
        slow=batch*row['weights']>250_000_000 or row['network']=='Large'
        times=trials(model,training,slow)
        model.infer()
        if not np.isfinite(model.output()).all():
            raise ValueError('nonfinite output after timing')
        if isinstance(model,Native):
            row.update(allocated=model.allocated,peak=model.peak)
        else:
            row.update(allocated=torch.cuda.memory_allocated()-base,
                       peak=torch.cuda.max_memory_allocated()-base)
        row.update(util=monitor.probe(model),ms=times,status='passed')
    finally:
        if model is not None and not reuse:
            model.close()
