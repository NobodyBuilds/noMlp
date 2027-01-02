"""Build isolated DLLs with the project's own compiler discovery."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT/'deps.json').read_text())


def normalized(file):
    return file.read_text(encoding='utf-8-sig').rstrip('\n')+'\n'


def prepare(key):
    spec = LOCK[key]
    base = ROOT/'deps'/key
    if not base.exists():
        sp.run(['git', 'clone', '--no-checkout', 'https://github.com/'+spec['repo']+'.git',
                str(base)], check=True, timeout=150)
        sp.run(['git','-C',str(base),'checkout','--detach',spec['sha']],check=True)
    for path, digest in spec['files'].items():
        if hashlib.sha256(normalized(base/path).encode()).hexdigest()!=digest:
            raise ValueError(f'Unverified dependency {key}/{path}')
    if key == 'dual':
        # Keep the upstream GPU forward body verbatim. Omit Eigen-only CPU/CSV code.
        layer = normalized(base/'layer_types.cuh').split('struct DenseLayerGPU {')[1]
        body = normalized(base/'gpuBackend.cuh').split('void feedForwardGPU(')[1]
        (base/'gpu.inc').write_text('struct DenseLayerGPU {'+layer+
            '\nnamespace nnData { std::vector<DenseLayerGPU> layersGPU; }\n'
            'void feedForwardGPU('+body.split('//Backpropagate')[0],encoding='utf8')


def toolkits():
    paths = [shutil.which('nvcc')]
    paths += [Path(v)/'bin'/('nvcc.exe' if os.name=='nt' else 'nvcc')
              for k,v in os.environ.items() if k.startswith('CUDA_PATH')]
    if os.name=='nt':
        paths += sorted(Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA').glob('*/bin/nvcc.exe'),reverse=True)
    else:
        paths += sorted(Path('/usr/local').glob('cuda*/bin/nvcc'),reverse=True)
    return list(dict.fromkeys(str(Path(p).resolve()) for p in paths if p and Path(p).exists()))


def build(arch):
    out = ROOT/'build'
    out.mkdir(exist_ok=True)
    failures = {}
    for key in ('tiny','dual'):
        try:
            prepare(key)
        except Exception as e:
            failures[key]=str(e)
            print(e)
    # Reuse build.cmake without touching the repository's normal build or artifacts.
    script=(ROOT.parent/'build.cmake').read_text().replace(
        'set(source "${CMAKE_CURRENT_LIST_DIR}")',f'set(source "{ROOT.as_posix()}")')
    script=script.split('execute_process(COMMAND "${CMAKE_COMMAND}" --build')[0]
    (out/'configure.cmake').write_text(script)
    for nvcc in toolkits():
        env=os.environ.copy()
        env.update(TEMP=str(out),TMP=str(out))
        env.update(CUDACXX=nvcc,CUDA_PATH=str(Path(nvcc).parents[1]),
                   PATH=str(Path(nvcc).parent)+os.pathsep+env['PATH'])
        result=sp.run(['cmake','-DBUILD_DIR='+out.as_posix(),'-Dnvcc:FILEPATH='+Path(nvcc).as_posix(),
                       '-DCMAKE_CUDA_ARCHITECTURES='+arch,'-P',str(out/'configure.cmake')],env=env)
        if result.returncode==0:
            break
    else:
        raise RuntimeError('No compatible CUDA compiler found')
    # Restore the selected VS environment for each independent target on Windows.
    for key in ('native','tiny','dual'):
        if key in failures:
            continue
        cmd=['cmake','--build',str(out),'--config','Release','--target',key]
        if os.name=='nt':
            cl=Path((out/'compiler.txt').read_text().split('|')[0])
            setup=cl.parents[7]/'VC/Auxiliary/Build/vcvars64.bat'
            version='.'.join(cl.parents[3].name.split('.')[:2])
            env['NVCC_PREPEND_FLAGS']='--use-local-env'
            cmd=['cmd.exe','/d','/c', 'call',str(setup),'-vcvars_ver='+version,'&&',*cmd]
        if sp.run(cmd,env=env,cwd=ROOT).returncode:
            failures[key]='build failed (see compiler output)'
    return failures


if __name__=='__main__':
    print(build(sys.argv[1] if len(sys.argv)>1 else 'native'))

