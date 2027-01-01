"""Build, validate, time, and publish. Run from any working directory."""
import argparse
import ctypes as C
import datetime
import gc
import importlib.metadata as md
import json
import os
import platform
import random
import subprocess as sp
import sys

from build import ROOT, LOCK, build, toolkits

os.environ['NVIDIA_TF32_OVERRIDE']='0'
sys.path.insert(0,str(ROOT/'deps/python'))
for pkg in ('torch','numpy','Pillow'):
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        sys.exit(f'Missing {pkg}. Install benchmarks/requirements.txt with a CUDA-enabled PyTorch.')

import torch
import numpy as np
from models import SEED,dataset,reference,sync
from measure import evaluate, Monitor, launch

NETWORKS={'Tiny':[4,16,2], 'RL':[32,64,64,8], 'Small':[64,128,128,16],
          'Medium':[784,512,256,10], 'Large':[1024,2048,2048,512],
          'Uniform64':[16,64,64,16], 'Uniform128':[16,128,128,16]}
BATCHES=[1,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768]
TESTS=[('native','Adam'),('torch','Adam'),('tiny','SGD'),('torch','SGD'),
       ('dual','none'),('tcnn','FP16')]
RESULTS=ROOT/'results'


def command(*args):
    try:
        return sp.check_output(args,cwd=ROOT,text=True,stderr=sp.STDOUT,timeout=20).strip()
    except Exception as e:
        return str(e)


def hardware():
    gpu=torch.cuda.get_device_properties(0)
    cpu=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0]
        memory=(C.c_ulonglong*8)()
        memory[0]=64
        C.windll.kernel32.GlobalMemoryStatusEx(C.byref(memory))
        ram=memory[1]
    else:
        ram=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    out=ROOT/'build/compiler.txt'
    return dict(date=datetime.datetime.now().astimezone().isoformat(),cpu=cpu,ram=ram,
        threads=os.cpu_count(),gpu=gpu.name,sm=gpu.multi_processor_count,
        architecture=''.join(map(str,torch.cuda.get_device_capability())),vram=gpu.total_memory,
        driver=command('nvidia-smi','--query-gpu=driver_version','--format=csv,noheader','-i','0'),
        os=platform.platform(),python=platform.python_version(),seed=SEED,
        numpy=np.__version__,pillow=md.version('Pillow'),torch=torch.__version__,
        torch_git=torch.version.git_version,torch_cuda=torch.version.cuda,
        toolkit=[command(p,'--version').splitlines()[-2:] for p in toolkits()],
        compiler=out.read_text() if out.exists() else command('c++','--version').splitlines()[0],
        cmake=command('cmake','--version').splitlines()[0],
        nomlp=command('git','rev-parse','HEAD'),
        core_changes=command('git','status','--porcelain','--','../src','../include','../CMakeLists.txt'),
        pins={k:s['sha'] for k,s in LOCK.items()})


def tcnn_status(meta):
    try:
        import tinycudann
        meta['tcnn_version']=md.version('tinycudann')
        return None
    except Exception as e:
        detail=str(e)
        try:
            p=sp.run(['git','ls-remote','https://github.com/'+LOCK['tcnn']['repo']+'.git','HEAD'],
                     text=True,capture_output=True,timeout=12)
            if p.returncode:
                detail+=' / '+p.stderr.strip()
        except Exception as exc:
            detail+=' / '+str(exc)
        return detail


def skip(key,uniform,batch,failures):
    if key=='tcnn':
        if not uniform:
            return 'unsupported','bias-bearing architecture outside FullyFusedMLP track'
        if batch%256:
            return 'unsupported','batch not divisible by 256, no padding'
    if key in failures:
        return 'unavailable',failures[key]
    return None,None


def save(path,doc):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def execute(args):
    if not torch.cuda.is_available():
        sys.exit('A CUDA-enabled PyTorch and GPU are required.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(SEED)
    arch=''.join(map(str,torch.cuda.get_device_capability()))
    failures={} if args.no_build else build(arch)
    meta=hardware()
    reason=tcnn_status(meta)
    if reason and not args.no_build and not args.skip_tcnn_build and 'Could not resolve host' not in reason:
        try:
            from install_tcnn import install
            install(arch)
            import importlib
            importlib.invalidate_caches()
            reason=tcnn_status(meta)
        except Exception as exc:
            reason=str(exc)
    if reason:
        failures['tcnn']=reason
    meta['unavailable']=failures
    monitor=Monitor()
    RESULTS.mkdir(exist_ok=True)
    path=RESULTS/('smoke.json' if args.smoke else 'raw.json')
    doc=dict(hardware=meta,rows=[])
    if args.resume and path.exists():
        doc=json.loads(path.read_text())
        for k in ('gpu','nomlp','torch','pins','unavailable','driver','core_changes'):
            if meta[k]!=doc['hardware'][k]:
                sys.exit('Cannot resume after a backend or hardware change')
        # Re-evaluate eligibility only for missing, untimed binding cases.
        for r in doc['rows']:
            if r['key']=='tcnn' and r['status'] in ('unsupported','unavailable'):
                status,detail=skip('tcnn',r['network'].startswith('Uniform'),r['batch'],failures)
                if status:
                    r.update(status=status,reason=detail)
        save(path,doc)
    if 'native' not in failures and 'launch' not in doc['hardware']:
        doc['hardware']['launch']=launch()
    # Initialize lazy CUDA, cuBLAS and optimizer infrastructure outside model timings.
    from models import Torch
    for opt in ['Adam','SGD']:
        m=Torch([4,16,2],16,opt)
        m.load(dataset([4,16,2],16,False))
        m.train()
        del m
    sync()
    rng=random.Random(SEED)
    for name,shape in NETWORKS.items():
        if args.smoke and name not in ('Tiny','Uniform64'):
            continue
        cache=[]
        uniform=name.startswith('Uniform')
        weights=sum(i*j for i,j in zip(shape,shape[1:]))
        limit={'Large':8192,'Medium':16384}.get(name,32768)
        for batch in ([256] if args.smoke else [n for n in BATCHES if n<=limit]):
            order=TESTS.copy()
            rng.shuffle(order)
            done={(r['key'],r['optimizer']) for r in doc['rows']
                  if r['network']==name and r['batch']==batch}
            if len(done)==len(order):
                continue
            data=dataset(shape,batch,uniform)
            truth=None
            gc.collect()
            torch.cuda.empty_cache()
            try:
                truth=reference(data)
            except torch.cuda.OutOfMemoryError:
                pass
            torch.cuda.empty_cache()
            for key,opt in order:
                if (key,opt) in done:
                    continue
                row=dict(key=key,optimizer=opt,network=name,shape=shape,batch=batch,
                         weights=weights,parameters=weights+(0 if key=='tcnn' else sum(shape[1:])))
                status,reason=skip(key,uniform,batch,failures)
                if status:
                    row.update(status=status,reason=reason)
                elif truth is None:
                    row.update(status='oom',reason='FP64 reference exceeded available memory')
                else:
                    print(name,batch,key,opt,flush=True,end=' ')
                    try:
                        evaluate(row,data,truth,monitor,cache)
                    except Exception as e:
                        oom=isinstance(e,torch.cuda.OutOfMemoryError) or any(
                            s in str(e).lower() for s in ('out of memory','allocation failed'))
                        row.update(status='oom' if oom else 'failed',reason=str(e)[:500])
                    print(row['status'],row.get('reason',''),flush=True)
                doc['rows'].append(row)
                save(path,doc)
            del data,truth
        for model in cache:
            model.close()
    if not args.smoke:
        if any(r['network']=='Medium' and r['batch']==16 and r['key']=='native'
               and r.get('reason')=='checks: update' for r in doc['rows']):
            from diagnose import replay
            doc['diagnostic']=replay()
            save(path,doc)
        if args.with_modes:
            cmd=[sys.executable,str(ROOT/'modes.py')]
            if args.no_build: cmd.append('--no-build')
            if args.resume: cmd.append('--resume')
            sp.run(cmd,check=True)
        from report import publish
        publish(path)
        from verify import verify
        verify()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-modes',action='store_true',help='Run LibTorch, torch.compile and the direct FP16 kernel controls')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--skip-tcnn-build',action='store_true',help='Skip the optional binding build')
    parser.add_argument('--no-build',action='store_true')
    parser.add_argument('--resume',action='store_true')
    execute(parser.parse_args())

