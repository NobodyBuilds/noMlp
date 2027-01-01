"""Compile supplemental adapters against the active PyTorch installation and CUDA."""
from pathlib import Path
import os
import subprocess as sp
import sys
from importlib.util import find_spec
from build import ROOT, toolkits


def compile_mode(name,arch):
    out=ROOT/'build'
    out.mkdir(exist_ok=True)
    torch=Path(find_spec('torch').origin).parent
    lib=torch/'lib'
    inc=torch/'include'
    env=os.environ.copy()
    env.update(TMP=str(out),TEMP=str(out))
    if os.name=='nt':
        compilers=(out/'compiler.txt').read_text().split('|')
        cl,nvcc=map(Path,compilers)
        version='.'.join(cl.parents[3].name.split('.')[:2])
        base=['cmd.exe','/d','/c','call',str(cl.parents[7]/'VC/Auxiliary/Build/vcvars64.bat'),
              '-vcvars_ver='+version,'&&']
        if name=='tcnn':
            cmd=[str(nvcc),'--use-local-env','-std=c++17','-arch=sm_'+arch,'-O3',
                 '--shared','-Xcompiler=/MD',str(ROOT/'tcnn.cu'),'-o','tcnn.dll']
        else:
            cmd=[str(cl),'/nologo','/O2','/LD','/MD','/EHsc','/std:c++20','/bigobj',
                 '/I'+str(inc),str(ROOT/'libtorch.cpp'),'/link','/LIBPATH:'+str(lib),
                 'torch_cpu.lib','torch_cuda.lib','torch.lib','c10.lib','/OUT:libtorch.dll']
    else:
        base=[]
        if name=='tcnn':
            cmd=[toolkits()[0],'-std=c++17','-arch=sm_'+arch,'-O3','--shared','-Xcompiler=-fPIC',
                 str(ROOT/'tcnn.cu'),'-o','libtcnn.so']
        else:
            import torch as pt
            cmd=['c++','-std=c++20','-O3','-fPIC','-shared','-I'+str(inc),
                 '-D_GLIBCXX_USE_CXX11_ABI='+str(int(pt.compiled_with_cxx11_abi())),
                 str(ROOT/'libtorch.cpp'),'-L'+str(lib),'-Wl,-rpath,'+str(lib),
                 '-ltorch_cpu','-ltorch_cuda','-ltorch','-lc10','-o','liblibtorch.so']
    sp.run(base+cmd,cwd=out,check=True,env=env)


if __name__=='__main__':
    compile_mode(sys.argv[1],sys.argv[2])
