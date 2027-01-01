"""Publication plots from verified rows only."""
import math
from collections import defaultdict
from draw import Figure, INK, MUTED, GRID, COLORS
from process import ORDER, OUT

DEST=OUT/'graphs'


def fmt(x):
    if x>=1e6: return f'{x/1e6:g}M'
    if x>=1000: return f'{x/1000:g}k'
    return f'{x:.3g}'


def axis(values,log=False,base=False):
    lo,hi=min(values),max(values)
    if log:
        lo,hi=math.log10(lo),math.log10(hi)
        if hi-lo<.6:
            lo-=.3
            hi+=.3
        lo-=.08
        hi+=.08
        ticks=[a*10**i for i in range(math.floor(lo),math.ceil(hi)+1)
               for a in ([1] if hi-lo>2.6 else [1,2,5]) if lo<=math.log10(a)+i<=hi]
        if base and 1 not in ticks:
            ticks.append(1)
        return lambda v:(math.log10(v)-lo)/(hi-lo),ticks
    hi=max(hi,1e-9)
    power=10**math.floor(math.log10(hi/4))
    stride=next(v*power for v in (1,2,2.5,5,10) if v*power>=hi/5)
    ticks=[i*stride for i in range(math.ceil(hi/stride)+1)]
    return lambda v:v/ticks[-1],ticks


def panel(f,box,title,series,mode='batch',log=True,base=False):
    x,y,w,h=box
    f.text(x,y-30,title,19,True)
    if not series:
        f.text(x+w/2,y+h/2,'No verified measurements',anchor='m')
        return
    xs,ys=zip(*(pt for pts in series.values() for pt in pts))
    if mode=='batch':
        xn=lambda n: math.log2(n)/15
        xt=[1,16,64,256,1024,4096,16384,32768]
    elif mode=='half':
        xn=lambda n:(math.log2(n)-8)/7
        xt=[256,512,1024,2048,4096,8192,16384,32768]
    elif mode=='params':
        xn,xt=axis(xs,True)
    else:
        xn,xt=axis(xs)
    yn,yt=axis(list(ys)+([1] if base else []),log,base)
    xx=lambda a:x+w*xn(a)
    yy=lambda b:y+h*(1-yn(b))
    for a in xt:
        f.line(xx(a),y,xx(a),y+h)
        f.text(xx(a),y+h+19,fmt(a) if mode not in ('batch','half') else str(a) if a<1024 else str(a//1024)+'k',
               14,color=MUTED,anchor='m')
    for b in yt:
        f.line(x,yy(b),x+w,yy(b))
        f.text(x-12,yy(b),fmt(b)+('×' if base else ''),14,color=MUTED,anchor='r')
    if base:
        f.line(x,yy(1),x+w,yy(1),INK,1.7,True)
    for (name,dash),points in sorted(series.items(),key=lambda kv:kv[0][0]=='noMlp'):
        color=COLORS[name]
        path=[(xx(a),yy(b)) for a,b in sorted(points)]
        for p,q in zip(path,path[1:]):
            # Do not interpolate across excluded powers of two.
            if mode=='batch' and q[0]-p[0]>w/15*(4.1 if p[0]==x else 1.1):
                continue
            f.line(*p,*q,color,2.7 if name=='noMlp' else 2,dash)
        for p in path:
            f.dot(*p,color,3.6 if len(path)<30 else 1.8)


def panels(rows,file,title,unit,get,mode='batch',log=True,base=False):
    groups=defaultdict(lambda:defaultdict(list))
    names=set()
    for r in rows:
        pairs=get(r)
        if not pairs:
            continue
        name=r['label']
        for a,b in pairs:
            if b is None or (log and b<=0):
                continue
            key=r['network']
            groups['Uniform' if key.startswith('Uniform') else key][name,key=='Uniform128'].append((a,b))
            names.add(name)
    if not names:
        return
    f=Figure(title,unit+'   •   FP32   •   Uniform widths 64 solid / 128 dashed')
    f.legend(names)
    for i,key in enumerate(ORDER[:5]+['Uniform']):
        x,y=110+i%2*690,222+i//2*335
        panel(f,(x,y,575,234),key,groups[key],mode,log,base)
    xlabel={'batch':'Batch size   ·   log₂ scale   ·   k = 1,024 samples',
            'time':'Cumulative synchronized training time (ms)','iteration':'Training iteration'}[mode]
    f.text(720,1217,xlabel,18,True,anchor='m')
    f.save(DEST/file)


def heat(rows,op):
    data={(r['network'],r['batch']):r['metrics'][op].get('vs_pytorch')
          for r in rows if r['key']=='native'}
    if not any(data.values()): return
    batches=sorted(set(r['batch'] for r in rows))
    f=Figure('noMlp relative to PyTorch   /   '+('Adam training' if op=='train' else 'Inference'),
             'Median PyTorch time ÷ noMlp time   •   Teal above 1× favors noMlp   •   Orange below 1× favors PyTorch   •   FP32',h=688)
    width=1210/len(batches)
    for j,b in enumerate(batches):
        x=177+j*width
        f.text(x+width/2,152,b,16,True,anchor='m')
        for i,net in enumerate(ORDER):
            y=178+i*60
            if not j: f.text(154,y+27,net,16,True,anchor='r')
            v=data.get((net,b))
            color='#EDF1F5'
            a=0
            if v:
                a=min(1,abs(math.log2(v))/3)**.65
                rgb=(0,113,104) if v>=1 else (183,65,22)
                color='#'+''.join(f'{round(248+(c-248)*a):02x}' for c in rgb)
            f.rect(x,y,width-4,55,color)
            f.text(x+width/2-2,y+27,(f'{v:.2f}×' if v>=.01 else f'{v:.3f}×') if v else '—',
                   15,True,'white' if a>.66 else INK,'m')
    f.text(775,633,'Batch size   ·   — indicates no verified pair',17,color=MUTED,anchor='m')
    f.save(DEST/('heatmap_'+op))


def breakdown(rows):
    bars=[r for r in rows if r['batch']==256 and 'train' in r['metrics']]
    if not bars: return
    f=Figure('Training components at batch 256',
             'Share of summed component medians   •   Independent CUDA intervals exclude zeroing   •   Right column shows the measured full step',
             h=240+len(bars)*37)
    parts=[('forward','#267A88'),('backward','#3F5493'),('step','#D69533')]
    for i,(k,c) in enumerate(parts):
        f.rect(363+200*i,134,24,15,c)
        f.text(397+200*i,141,'Optimizer' if k=='step' else k.title(),17,True)
    f.text(1360,142,'Full step (ms)',17,True,anchor='r')
    for i,r in enumerate(sorted(bars,key=lambda r:(ORDER.index(r['network']),r['optimizer'],r['label']))):
        y=190+i*37
        f.text(48,y,r['network'],16,True)
        f.text(184,y,{'PyTorch':'PyTorch Adam','tiny-nn':'tiny-nn SGD'}.get(r['label'],r['label']),
               16,True,COLORS[r['label']])
        x=363
        total=sum(r['metrics'][k]['median_ms'] for k,_ in parts)
        for k,c in parts:
            w=r['metrics'][k]['median_ms']/total*833
            f.rect(x,y-13,w,26,c)
            if w>60:
                f.text(x+w/2,y,f'{100*w/833:.0f}%',14,True,'white' if k!='step' else INK,'m')
            x+=w
        f.text(1360,y,f"{r['metrics']['train']['median_ms']:.4f}",16,True,anchor='r')
    f.save(DEST/'step_breakdown')


def plot(index):
    DEST.mkdir(exist_ok=True)
    rows=[r for r in index.values() if r['precision']=='FP32']
    mixed=[r for r in index.values() if r['precision']=='FP16']
    if mixed:
        f=Figure('tiny-cuda-nn   /   FP16 inference','FullyFusedMLP   •   Uniform widths 64 solid / 128 dashed   •   No cross-precision ratios',h=650)
        for i,(title,k) in enumerate([('Inference (ms)','median_ms'),('Throughput (samples/s)','samples_s')]):
            series=defaultdict(list)
            for r in mixed:
                series[r['label'],r['network']=='Uniform128'].append((r['batch'],r['metrics']['inference'][k]))
            panel(f,(110+690*i,200,569,303),title,series)
        f.text(720,582,'Batch size   ·   k = 1,024 samples',18,True,anchor='m')
        f.save(DEST/'fp16_inference')
    infer=[r for r in rows if r['label']!='PyTorch SGD']
    def metric(op,k):
        return lambda r:[(r['batch'],r['metrics'].get(op,{}).get(k))]
    for op,display in [('inference','Inference'),('train','Training step'),('forward','Forward'),
                       ('backward','Backward'),('step','Optimizer'),('inference_e2e','End-to-end inference'),
                       ('train_e2e','End-to-end training')]:
        panels(infer if op.startswith('inference') or op=='forward' else rows,op+'_latency',
               display+' latency','Median milliseconds   •   Lower is better',metric(op,'median_ms'))
    for op,name,subset in [('inference','Inference',infer),('train','Training',rows)]:
        panels(subset,op+'_throughput',name+' throughput',
               'Samples/s from median single-call time',metric(op,'samples_s'))
        panels(subset,op+'_gflops',name+' effective GFLOPS',
               'Dense matrix operations only   •   GFLOP/s',metric(op,'gflops'))
        panels([r for r in subset if r['key']!='torch'],op+'_speedup',name+' speedup over PyTorch',
               'Matched baseline ÷ model time   •   Above 1× is faster',metric(op,'vs_pytorch'),base=True)
        heat(rows,op)
    for k in ('allocated','peak'):
        panels(rows,k+'_vram',k.title()+' buffer memory',
               'MiB   •   Excludes driver and library workspace   •   Large noMlp capacity 8192',
               lambda r:[(r['batch'],r[k]/2**20)])
    for k in ('gpu','cpu'):
        panels(infer,k+'_utilization',k.upper()+' utilization during inference',
               'Device-wide NVML (%)' if k=='gpu' else 'Process share of total CPU (%)',
               lambda r:[(r['batch'],r['util'][k+'_pct'])],log=False)
    for i,mode in enumerate(('iteration','time')):
        panels(rows,'loss_'+mode,'Training loss by '+mode,
               'Batch 256   •   ½ sum of squared errors per sample   •   Fixed batch',
               lambda r:[(pt[i],pt[2]) for pt in r.get('loss',[])],mode)
    breakdown(rows)
    f=Figure('Scaling with model size','Batch 256   •   FP32   •   Dense weights and biases   •   Both axes logarithmic',h=660)
    f.legend({r['label'] for r in rows})
    for i,(title,value) in enumerate([('Inference (samples/s)',lambda r:r['metrics']['inference']['samples_s']),
                                     ('Peak buffer memory (MiB)',lambda r:r['peak']/2**20)]):
        series=defaultdict(list)
        for r in (infer if not i else rows):
            if r['batch']==256:
                series[r['label'],False].append((r['parameters'],value(r)))
        panel(f,(110+690*i,238,569,303),title,series,'params')
    f.text(720,607,'Parameter count',18,True,anchor='m')
    f.save(DEST/'parameters')


if __name__=='__main__':
    import json
    from process import summarize
    plot(summarize(json.loads((OUT/'raw.json').read_text())['rows']))
