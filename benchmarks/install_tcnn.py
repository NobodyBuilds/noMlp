"""Optional isolated build, using the binding's upstream setup with one compile job."""
import os
from pathlib import Path
import subprocess as sp
import sys
from build import ROOT, LOCK, toolkits


def install(arch):
    spec=LOCK['tcnn']
    src=ROOT/'deps/tcnn'
    if not src.exists():
        sp.run(['git','clone','--no-checkout','https://github.com/'+spec['repo']+'.git',str(src)],
               check=True,timeout=240)
        sp.run(['git','-C',str(src),'checkout','--detach',spec['sha']],check=True)
    actual=sp.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    if actual!=spec['sha']:
        raise ValueError('Local tiny-cuda-nn revision differs from deps.json')
    sp.run(['git','-C',str(src),'submodule','update','--init','--recursive'],check=True,timeout=600)
    env=os.environ.copy()
    out=ROOT/'build'
    env.update(TCNN_CUDA_ARCHITECTURES=arch,MAX_JOBS='1',TEMP=str(out),TMP=str(out))
    if toolkits():
        env['CUDA_HOME']=str(Path(toolkits()[0]).parents[1])
    cmd=[sys.executable,'-m','pip','install','--no-deps','--no-build-isolation',
         '--target',str(ROOT/'deps/python'),str(src/'bindings/torch')]
    if os.name=='nt':
        cl=Path((out/'compiler.txt').read_text().split('|')[0])
        version='.'.join(cl.parents[3].name.split('.')[:2])
        setup=cl.parents[7]/'VC/Auxiliary/Build/vcvars64.bat'
        env.update(NVCC_PREPEND_FLAGS='--use-local-env',DISTUTILS_USE_SDK='1')
        cmd=['cmd.exe','/d','/c','call',str(setup),'-vcvars_ver='+version,'&&',*cmd]
    sp.run(cmd,check=True,env=env)


if __name__=='__main__':
    import torch
    install(''.join(map(str,torch.cuda.get_device_capability())))
