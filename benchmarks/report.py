"""Regenerate all statistics, figures and the full report from recorded trials."""
from collections import Counter, defaultdict
from statistics import median
from comparisons import compare, variation
from process import ROOT, OUT, ORDER, NAMES, summarize, export, json


def table(headers, rows):
    def line(row):
        return '| '+' | '.join(str(a).replace('|','/').replace('\n',' ') for a in row)+' |'
    return '\n'.join([line(headers),line(['---']*len(headers))]+[line(r) for r in rows])


def fmt(v,places=3):
    return '—' if v is None else f'{v:,.{places}f}'


def ratio(v):
    return '—' if v is None else (f'{v:.3f}×' if v<.1 else f'{v:.2f}×')


def met(r,op,k='median_ms'):
    return r.get('metrics',{}).get(op,{}).get(k)


def speeds(index,op,batches=None,net=None):
    return [met(r,op,'vs_pytorch') for r in index.values() if r['key']=='native'
            and (batches is None or batches(r['batch'])) and (not net or r['network']==net)
            and met(r,op,'vs_pytorch') is not None]


def typical(v):
    return ratio(median(v)) if v else '—'


def overview(index):
    lines=[]
    for op,name in [('inference','Inference'),('train','Adam training'),
                    ('inference_e2e','Inference with copies'),('train_e2e','Adam training with copies')]:
        vals=speeds(index,op)
        lines.append([name,len(vals),sum(v>1 for v in vals),sum(v<1 for v in vals),
                      typical(vals),typical(speeds(index,op,lambda b:b<=64)),
                      typical(speeds(index,op,lambda b:b>=1024))])
    return table(['Workload','Pairs','noMlp faster','PyTorch faster','All','Batch ≤64','Batch ≥1024'],lines)


def snapshot(index,short=False):
    lines=[]
    for net in ORDER:
        def get(name,op):
            return met(index.get((net,256,name),{}),op)
        r=index.get((net,256,'noMlp'),{})
        line=[net,fmt(get('noMlp','inference'),4),fmt(get('PyTorch','inference'),4),
              ratio(met(r,'inference','vs_pytorch')),fmt(get('noMlp','train'),4),
              fmt(get('PyTorch','train'),4),ratio(met(r,'train','vs_pytorch'))]
        if not short:
            line.extend([fmt(get('tiny-nn','inference'),4),fmt(get('Dual-Backend-MLP','inference'),4)])
        lines.append(line)
    return table(['Network','noMlp infer','Torch infer','Infer ratio','noMlp Adam','Torch Adam',
                  'Adam ratio']+([] if short else ['tiny-nn infer','Dual infer']),lines)


def hardware(h):
    lines=[('Run started',h['date']),('GPU',f"{h['gpu']} · {h['vram']/2**20:,.0f} MiB · SM {h['architecture']} · {h['sm']} multiprocessors"),
        ('CPU',f"{h['cpu']} · {h['threads']} logical processors"),('Physical RAM visible',f"{h['ram']/2**30:.2f} GiB"),
        ('Operating system',h['os']),('NVIDIA driver',h['driver']),('CUDA toolkits',' · '.join(' / '.join(t) for t in h['toolkit'])),
        ('Release compiler',h['compiler'].replace('|',' · ')),('Build tool',h['cmake']),
        ('Python',h['python']+' · NumPy '+h['numpy']+' · Pillow '+h['pillow']),
        ('noMlp',h['nomlp']+' · '+(h['core_changes'] or 'clean core')),
        ('PyTorch',h['torch']+' · CUDA '+h['torch_cuda']+' · '+str(h['torch_git']))]
    for k,v in h['pins'].items():
        lines.append((NAMES[k]+' source pin',v))
    if 'tcnn_version' in h:
        lines.append(('tiny-cuda-nn binding',h['tcnn_version']))
    return table(['Component','Recorded value'],lines)


def correctness(rows):
    by=defaultdict(list)
    for r in rows:
        by[(r['label'],r['optimizer'])].append(r)
    out=[]
    for (name,opt),cases in sorted(by.items()):
        counts=Counter(r['status'] for r in cases)
        worst=[]
        for k in ['inference','input','weights','biases','update']:
            errs=[r['checks'][k]['max_abs'] for r in cases if k in r.get('checks',{})]
            worst.append(f'{max(errs):.2e}' if errs else '—')
        out.append([name,opt,*[counts[k] for k in ('passed','failed','oom','unsupported','unavailable')],*worst])
    return table(['Backend','Track','Pass','Fail','OOM','Unsupported','Unavailable','Output','Input grad','dW','db','Update'],out)


def extremes(index):
    out=[]
    for name in sorted({r['label'] for r in index.values()}):
        for op in ('inference','train'):
            group=[r for r in index.values() if r['label']==name and op in r['metrics']]
            if not group: continue
            def rate(r): return met(r,op,'samples_s')
            def describe(r): return f"{r['network']} B{r['batch']} · {rate(r):,.0f}"
            out.append([name,op if op=='inference' else group[0]['optimizer'],
                        describe(max(group,key=rate)),describe(min(group,key=rate)),
                        fmt(max(r['peak'] for r in group)/2**20,2),
                        fmt(median(r['init_ms'] for r in group if 'init_ms' in r),2)
                        if any('init_ms' in r for r in group) else '—'])
    return table(['Run','Workload','Highest samples/s','Lowest samples/s','Max peak MiB','Median init ms'],out)


def scaling(index):
    out=[]
    for net in ORDER:
        native=[r for r in index.values() if r['network']==net and r['key']=='native']
        if not native: continue
        def best(op):
            row=max(native,key=lambda r:met(r,op,'samples_s'))
            return f"{met(row,op,'samples_s'):,.0f} at {row['batch']}"
        biggest=max(native,key=lambda r:r['batch'])
        out.append([net,best('inference'),best('train'),typical(speeds(index,'train',net=net)),
                    fmt(max(r['peak'] for r in native)/2**20,3),
                    biggest['batch'],*[fmt(met(biggest,k),4) for k in ['forward','backward','step']]])
    return table(['Shape','Best infer/s','Best train/s','Median Adam ratio','Peak MiB','Last pass B',
                  'Fwd ms','Bwd ms','Step ms'],out)


def findings(index,rows):
    out=[]
    for op,desc in [('train','Adam training'),('inference','inference')]:
        group=[r for r in index.values() if r['key']=='native' and met(r,op,'vs_pytorch')]
        if not group: continue
        def score(r): return met(r,op,'vs_pytorch')
        def case(r): return f"{r['network']} at batch {r['batch']:,} ({ratio(score(r))})"
        out.append(f"For {desc}, noMlp’s highest ratio was {case(max(group,key=score))}. "
                   f"The lowest was {case(min(group,key=score))}.")
    native=[r for r in index.values() if r['key']=='native' and r['batch']>=1024]
    if native:
        counts=Counter(max(('forward','backward','step'),key=lambda op:met(r,op)) for r in native)
        out.append(f"Among {len(native)} verified noMlp batches of 1,024 or more, backward was the longest isolated component in "
                   f"{counts['backward']}, forward in {counts['forward']} and the optimizer in {counts['step']}.")
    init=[r for r in rows if r['key']=='native' and 'init_ms' in r and r['status']=='passed']
    if init:
        r=max(init,key=lambda r:r['init_ms'])
        out.append(f"The longest recorded noMlp construction among passing cases took {r['init_ms']:,.1f} ms "
                   f"for {r['network']} at capacity {r['capacity']:,}. Reusing allocations can matter even for a single prediction.")
    for net in ('Medium','Large'):
        a=index.get((net,4096,'noMlp'))
        b=index.get((net,4096,'PyTorch'))
        if a and b:
            out.append(f"{net} at 4,096 used {a['peak']/2**20:.1f} MiB of tracked peak buffers in noMlp "
                       f"and {b['peak']/2**20:.1f} MiB in PyTorch Adam. Backward medians were "
                       f"{met(a,'backward'):.3f} ms and {met(b,'backward'):.3f} ms respectively.")
    return '\n\n'.join(out)


def details(index):
    out=[]
    for net in ORDER:
        lines=[]
        for r in sorted(index.values(),key=lambda r:(r['batch'],r['label'])):
            if r['network']!=net: continue
            lines.append([r['batch'],r['label'],*[fmt(met(r,k),4) for k in
                ('inference','forward','backward','step','train','inference_e2e','train_e2e')],
                fmt(met(r,'inference','samples_s'),0),fmt(met(r,'train','samples_s'),0),
                ratio(met(r,'train','vs_pytorch')),fmt(r['peak']/2**20,3)])
        out.extend(['### '+net,table(['Batch','Track','Infer','Fwd','Bwd','Opt','Train','Infer E2E',
                   'Train E2E','Infer/s','Train/s','Train vs Torch','Peak MiB'],lines)])
    return '\n\n'.join(out)


def traces(index):
    return table(['Shape','Run','Optimizer','Initial','After 50','Training ms'],
        [[r['network'],r['label'],r['optimizer'],fmt(r['loss'][0][2],6),
          fmt(r['loss'][-1][2],6),fmt(r['loss'][-1][1],2)]
         for r in index.values() if 'loss' in r])


def generate(doc,index):
    rows,h=doc['rows'],doc['hardware']
    out=['# noMlp performance on '+h['gpu'],
         'The table shows median ratios of PyTorch time to noMlp time. Above 1× favors noMlp. '
         'Each verified architecture and batch contributes one equally weighted ratio. '
         'The counts use strict inequalities, so ties contribute only to the pair count. '
         'Small differences are descriptive and have no significance test.',
         overview(index),findings(index,rows),
         '## Matched comparisons',
         'Each ratio is control time divided by candidate time. Burst rows cover the shorter cases only. '
         'They time eight calls between events, reducing the influence of a synchronization per call.',
         compare(index,table,ratio),
         '## Batch 256 across all networks',
         'Median GPU-resident milliseconds. All inference columns use the same FP32 task. '
         'A dash indicates an unavailable or excluded measurement.',
         snapshot(index),
         '![Adam training speedups](results/graphs/heatmap_train.png)',
         '## Coverage and correctness',
         'Maximum absolute errors below include failed validation attempts. An unsupported track has no timing. '
         'The two PyTorch entries provide matched optimizer controls. Dual covers inference only.',
         correctness(rows)]
    for k,reason in h['unavailable'].items():
        if k=='tcnn':
            out.append('**Primary sweep only.** The tiny-cuda-nn Python binding was unavailable. See the separate FP16 kernel track when supplemental results are present.')
        else:
            out.append(f'**{NAMES[k]} unavailable.** '+reason)
    failed=[]
    for r in rows:
        if r['status'] not in ('failed','oom'): continue
        bad=', '.join(f"{k} {v['max_abs']:.3e} ({v['tolerance_ratio']:.2f}× tolerance)"
                      for k,v in r.get('checks',{}).items() if not v['passed'])
        failed.append([r['network'],r['batch'],r['label'],r['status'],bad or r.get('reason')])
    if failed:
        out.extend(['### Cases excluded from timing',table(['Shape','Batch','Backend','Status','Reason'],failed),
            'A first-update error can exceed tolerance even when gradients pass. Adam divides by '
            '|gradient| + ε on step one, making small gradients sensitive to rounding. '
            'Each failing case needs individual investigation.'])
    if 'diagnostic' in doc:
        d=doc['diagnostic']
        out.append('### Medium, batch 16 · independent Adam replay')
        out.append(f"A separate replay examined noMlp’s largest first-update error, at layer {d['layer']} "
                   f"{d['kind']} {d['index']} (zero-based parameter indices). The FP64 gradient was "
                   f"{d['reference_gradient']:.8g} and the measured gradient was {d['gradient']:.8g}. "
                   f"The reference update was {d['reference_update']:.8g} and noMlp produced {d['update']:.8g}. "
                   f"Evaluating Adam analytically on noMlp’s own gradients gave a maximum absolute update discrepancy "
                   f"of {d['max_own_error']:.3g} across the model, compared with {d['reference_error']:.3g} "
                   "against the FP64 gradients. This diagnostic does not reinstate any excluded case or establish the cause for other shapes.")
    out.extend(['## Hardware and software',hardware(h),
                '### Network shapes',table(['Name','Widths','FP32 parameters','Batches requested'],[
                    [name,' → '.join(map(str,shape)),f"{sum((a+1)*b for a,b in zip(shape,shape[1:])):,}",
                     ', '.join(str(b) for b in sorted({r['batch'] for r in rows if r['network']==name}))]
                    for name in ORDER for shape in [next(r['shape'] for r in rows if r['network']==name)]]),
                '## Scaling and memory',
                'Peak rates are observed single-call throughput within the tested range. '
                'The final three columns show independently measured component latencies at the largest passing batch.',
                scaling(index),'### Best and worst observed rates',
                'B denotes batch size. Throughput extremes span different amounts of work per sample. '
                'Memory and construction describe the model across its cases, including training buffers where applicable.',
                extremes(index)])
    if h.get('launch'):
        out.append(f"An empty 1-thread kernel took a median {median(s['submit_us'] for s in h['launch']):.2f} µs "
                   f"per host submission and {median(s['drained_us'] for s in h['launch']):.2f} µs including final synchronization "
                   "across 15 groups of 256 launches after 100 warm-ups. This is a driver and queue probe. "
                   "It cannot be subtracted from individual library timings.")
    out.extend(['## Hypotheses and optimization experiments',
        '1. For small batches, Python dispatch and CUDA scheduling may dominate. Use the CUDA Graph and '
        'native LibTorch results alongside eager mode. Check the burst rows for sensitivity to synchronization.\n'
        '2. In [backpropbatched.cu](../src/backpropbatched.cu), each weight-gradient thread loops over the batch. '
        'Test tiled reductions or a GEMM implementation first where backward dominates. Profile memory traffic and active warps to distinguish causes.\n'
        '3. [step.cu](../src/step.cu) refreshes the transposed weights after every Adam update. '
        'Time that kernel separately before testing a fused layout update. The index and duplicate weight arrays also consume memory.\n'
        '4. [wb.h](../src/wb.h) performs CPU orthogonalization before custom weights are loaded. '
        'Profile that stage during large-model construction and consider an explicit supplied-weights initialization path.',
        '## Timing variability',
        'A high p95 relative to the median indicates that some individual calls ran much slower. '
        'The worst column is the largest within-case ratio. It can reflect scheduling, contention or clock changes.',
        variation(index,table,ratio),
        '## Fixed-batch convergence',traces(index),
        (ROOT/'method.md').read_text(encoding='utf8').strip(),
        '## Reproduction and data',
        'Run `python benchmarks/run.py --with-modes` from the repository root. Run `python benchmarks/report.py` to regenerate '
        'the tables and plots from [raw.json](results/raw.json) and [modes.json](results/modes.json) without CUDA. See [setup](README.md) for dependencies and optional adapters.',
        '[Case status and memory](results/cases.csv) · [Correctness](results/correctness.csv) · '
        '[All repetitions](results/timings.csv) · [Summary CSV](results/summary.csv) · '
        '[Summary JSON](results/summary.json) · [Loss traces](results/convergence.csv) · [PNG and SVG plots](results/graphs/)',
        '## Detailed verified timings',
        'All latency columns use milliseconds. E2E includes host transfers. PyTorch denotes the Adam control unless marked SGD. '
        'tiny-nn uses SGD. The speedup column compares only matching optimizers.',
        details(index)])
    return '\n\n'.join(out)+'\n'


def publish(path):
    from graphs import plot
    doc=json.loads(path.read_text(encoding='utf8'))
    rows=doc['rows']
    if len(rows)!=528 or len({(r['network'],r['batch'],r['key'],r['optimizer']) for r in rows})!=528:
        raise ValueError('Refusing to publish a partial sweep')
    index=summarize(rows)
    if not index:
        raise ValueError('No passing cases')
    export(rows)
    plot(index)
    from mode_report import publish_modes
    extra=publish_modes(doc,table,fmt,ratio)
    report=generate(doc,index)
    if extra:
        marker='## Matched comparisons'
        report=report.replace(marker,extra+'\n\n'+marker)
    (ROOT/'BENCHMARK_REPORT.md').write_text(report,encoding='utf8')
    print('Published',len(index),'verified rows')


if __name__=='__main__':
    publish(OUT/'raw.json')
