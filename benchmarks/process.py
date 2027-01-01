"""Pure postprocessing. All ratios join on network, batch, precision and workload."""
import csv
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
NAMES={'native':'noMlp','torch':'PyTorch','dual':'Dual-Backend-MLP','tiny':'tiny-nn','tcnn':'tiny-cuda-nn'}
NAMES.update({'cpp':'LibTorch','graphs':'PyTorch compiled','half':'PyTorch FP16','fused':'tiny-cuda-nn kernel'})
ORDER=['Tiny','RL','Small','Medium','Large','Uniform64','Uniform128']


def label(r):
    if r['key']=='torch' and r['optimizer']=='SGD':
        return 'PyTorch SGD'
    return NAMES[r['key']]


def percentile(values,p):
    s=sorted(values)
    i=(len(s)-1)*p
    a=int(i)
    return s[a]+(s[min(a+1,len(s)-1)]-s[a])*(i-a)


def summarize(rows):
    index={}
    for r in rows:
        r['label']=label(r)
        r['precision']='FP16' if r['key'] in ('tcnn','fused','half') else 'FP32'
        if r['status']!='passed':
            continue
        assert r['checks'] and all(c['passed'] for c in r['checks'].values())
        index[r['network'],r['batch'],label(r)]=r
        r['metrics']={}
        for op,samples in r['ms'].items():
            t=st.median(samples)
            assert min(samples)>0
            n=r['batch']
            work={'inference':2,'forward':2,'backward':4,'train':6,'step':0}[op.split('_')[0]]
            r['metrics'][op]=dict(n=len(samples),median_ms=t,median_us=t*1000,
                mean_ms=st.mean(samples),sd_ms=st.stdev(samples),p5_ms=percentile(samples,.05),
                p95_ms=percentile(samples,.95),p99_ms=percentile(samples,.99),
                samples_s=n*1000/t if work else None,
                gflops=work*n*r['weights']/t/1e6 if work else None)
    for r in index.values():
        for op,m in r['metrics'].items():
            if r['precision']!='FP32':
                continue
            # Standalone backward includes optimizer-specific gradient normalization.
            specific=op.startswith('train') or op in ('step','backward')
            torch='PyTorch SGD' if specific and r['optimizer']=='SGD' else 'PyTorch'
            for base,name in [('pytorch',torch),('nomlp','noMlp')]:
                other=index.get((r['network'],r['batch'],name))
                if not other or op not in other['metrics']:
                    continue
                if specific and other['optimizer']!=r['optimizer']:
                    continue
                m['vs_'+base]=other['metrics'][op]['median_ms']/m['median_ms']
    return index


def write_csv(name,rows):
    if not rows:
        return
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def export(rows,prefix=''):
    cases,summary,raw,checks,loss=[],[],[],[],[]
    for r in rows:
        base={k:r[k] for k in ('network','batch','label','optimizer','precision','parameters','status')}
        cases.append(dict(base,training_status='unsupported' if r['optimizer'] in ('none','FP16') else r['status'],
            reason=r.get('reason'),init_ms=r.get('init_ms'),
            capacity=r.get('capacity'),allocated_bytes=r.get('allocated'),peak_bytes=r.get('peak'),
            gpu_pct=r.get('util',{}).get('gpu_pct'),cpu_pct=r.get('util',{}).get('cpu_pct')))
        for check,c in r.get('checks',{}).items():
            checks.append(dict(base,check=check,**c))
        if r['status']!='passed':
            continue
        for op,m in r['metrics'].items():
            summary.append(dict(base,operation=op,**m))
            for i,t in enumerate(r['ms'][op]):
                raw.append(dict(base,operation=op,repetition=i+1,ms=t))
        for i,t,l in r.get('loss',[]):
            loss.append(dict(base,iteration=i,elapsed_ms=t,loss=l))
    for name,data in [('cases',cases),('summary',summary),('timings',raw),
                      ('correctness',checks),('convergence',loss)]:
        write_csv(prefix+name+'.csv',data)
    (OUT/(prefix+'summary.json')).write_text(json.dumps(summary,indent=1),encoding='utf8')
