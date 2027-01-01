"""Join execution modes only on the same shape, batch, precision and workload."""
from collections import defaultdict
import json
from statistics import median

from process import OUT, ORDER, summarize, export




def read_modes(base):
    path=OUT/'modes.json'
    if not path.exists():
        return None
    doc=json.loads(path.read_text(encoding='utf8'))
    for k in ('gpu','architecture','driver','torch','torch_git','nomlp','pins','core_changes'):
        if base['hardware'][k]!=doc['hardware'][k]:
            raise ValueError('Mismatched mode results for '+k+'. Rerun modes.py.')
    expected={(key,net,b) for key in ('cpp','graphs') for net in ORDER for b in (1,256,4096)}
    expected.update((key,net,2**p) for key in ('fused','half') for net in ORDER[-2:] for p in range(8,16))
    rows=doc['rows']
    if len(rows)!=len(expected) or {(r['key'],r['network'],r['batch']) for r in rows}!=expected:
        raise ValueError('Incomplete supplementary file. Run python benchmarks/modes.py --resume.')
    return doc


def pair_values(index,a,b,op,batches=None):
    for (net,batch,label),r in index.items():
        if label!=a or (batches and batch not in batches):
            continue
        other=index.get((net,batch,b))
        if not other or op not in other['metrics'] or op not in r['metrics']:
            continue
        assert r['precision']==other['precision']
        if op=='train':
            assert r['optimizer']==other['optimizer']=='Adam'
        yield other['metrics'][op]['median_ms']/r['metrics'][op]['median_ms']


def scores(index,table,ratio,subset):
    rows=[]
    for a,competitors in [('noMlp',['PyTorch','PyTorch compiled','LibTorch']),
                          ('tiny-cuda-nn kernel',['PyTorch FP16'])]:
        for b in competitors:
            for op in (['inference','train'] if a=='noMlp' else ['inference']):
                if not subset and b!='PyTorch': continue
                if subset and b=='PyTorch' and a=='noMlp':
                    batches={1,256,4096}
                else:
                    batches=None
                values=list(pair_values(index,a,b,op,batches))
                if not values: continue
                wins=sum(v>1 for v in values)
                losses=sum(v<1 for v in values)
                count=len(values)
                rows.append([a,b,op,count,ratio(median(values)),ratio(max(values)),ratio(1/min(values)),
                             f'{100*wins/count:.2f}%',f'{100*losses/count:.2f}%',count-wins-losses])
    return table(['A','B','Task','Pairs','Median B/A time','Best A speedup','Best B speedup',
                  'A wins','B wins','Ties'],rows)


def publish_modes(base,table,fmt,ratio):
    doc=read_modes(base)
    if not doc: return ''
    rows=doc['rows']
    index=summarize(base['rows']+rows)
    for r in rows:
        if r['status']!='passed' or r['precision']!='FP16':
            continue
        other=index.get((r['network'],r['batch'],'PyTorch FP16'))
        if other:
            for op,m in r['metrics'].items():
                m['vs_torch_half']=other['metrics'][op]['median_ms']/m['median_ms']
    export(rows,'modes_')
    mode_plots(index)
    out=['## Matched wins and execution modes',
         'A speedup above 1× means A finished sooner. Maximums are individual observations. '
         'The two win columns count strict differences in per-case medians. No speedup crosses precision tracks.',
         '### Full FP32 sweep',scores(index,table,ratio,False),
         '### PyTorch execution subset and separate FP16 sweep',
         'The FP32 subset uses batches 1, 256 and 4,096 across seven architectures. '
         'The FP16 rows cover every tested compatible uniform network and batch. Each pair must pass validation on both sides.',
         scores(index,table,ratio,True),
         'The supplemental run started '+doc['hardware']['date']+'. It reuses the earlier noMlp and eager measurements. '
         'The same GPU, driver, core revision, PyTorch build, seed, objective, validation thresholds and timing routines apply. '
         'Power, clocks and system load can vary between sessions. These are pairwise comparisons, not a multiway ranking.',
         'The compiled run uses torch.compile with the cudagraphs backend, static shapes and fullgraph=True on the network. '
         'The loss gradient and fused Adam call stay outside the compiled network. Four warm-up inference and training pairs '
         'precede validation. Reported latency excludes compilation. The native C++ adapter calls ATen linear, tanh, '
         'autograd and fused Adam in the same PyTorch distribution. A full native step uses a single bridge call. '
         'Setup costs differ across adapters and exclude the compiled model’s lazy capture.',
         'This machine lacked Triton. The default Inductor backend raised TritonMissing, so no Inductor result is claimed. '
         'Graph capture changed the allocator baseline, producing negative deltas in some trials. Compiled-mode memory columns are intentionally blank. '
         'The original counter deltas are retained in modes.json for diagnosis. CPU and GPU utilization are separate probes.',
         '### Native and compiled FP32 results',
         'Median GPU-resident milliseconds. The two speedup columns divide that PyTorch mode’s time by noMlp time. '
         'See [supplemental distributions](results/modes_summary.csv) for per-stage statistics, percentiles and repeated bursts.']
    lines=[]
    for r in rows:
        if r['key'] not in ('cpp','graphs') or r['status']!='passed': continue
        m=r['metrics']
        def relative(op):
            v=m[op].get('vs_nomlp')
            return ratio(1/v if v else None)
        lines.append([r['network'],r['batch'],r['label'],fmt(m['inference']['median_ms'],4),
                      relative('inference'),fmt(m['train']['median_ms'],4),relative('train'),
                      fmt(m['forward']['median_ms'],4),fmt(m['backward']['median_ms'],4),
                      fmt(m['step']['median_ms'],4)])
    out.append(table(['Network','B','Mode','Infer','noMlp infer','Adam','noMlp Adam','Fwd','Bwd','Opt'],lines))
    out.extend(['### FP16 inference only',
        'The full tiny-cuda-nn binding and its recursive dependencies could not be fetched from this machine. '
        'The separate benchmark builds the [pinned NVIDIA source](https://github.com/NVlabs/tiny-cuda-nn/blob/'+
        doc['hardware']['pins']['tcnn']+'/src/fully_fused_mlp.cu) directly. '
        'The [vendored excerpts](vendor/tcnn_inference.cuh) retain the upstream WMMA inference kernel, launch geometry, '
        'shared-memory settings, tanh and identity activation paths. [Host glue](tcnn.cu) supplies minimal matrix views. '
        'It measures the native FullyFusedMLP inference path, excluding Python binding, encoding, JIT and training. '
        'The original binding-only rows in raw.json remain unavailable. The supplemental rows carry the executed kernel results.',
        'Both paths use 16 inputs and outputs, two hidden layers of width 64 or 128, no biases, FP16 inputs and weights rounded once from the seeded data, '
        'and FP16 output. PyTorch uses eager functional linear operations and tanh. Internal accumulation can differ. '
        'The reference promotes the same quantized values to FP64. Batches below 256 were skipped without padding. '
        'noMlp lacks this FP16 path. No FP16 Adam or noMlp speedup is reported.'])
    lines=[]
    for net in ORDER[-2:]:
        for b in (2**p for p in range(8,16)):
            pair=[index.get((net,b,n)) for n in ('tiny-cuda-nn kernel','PyTorch FP16')]
            if not all(pair): continue
            a,c=[r['metrics']['inference'] for r in pair]
            lines.append([net,b,fmt(a['median_us'],2),fmt(c['median_us'],2),
                          fmt(a['samples_s'],0),fmt(c['samples_s'],0),ratio(a['vs_torch_half'])])
    out.append(table(['Shape','B','NVIDIA µs','Torch µs','NVIDIA samples/s','Torch samples/s','NVIDIA speedup'],lines))
    out.append('The NVIDIA kernel and PyTorch control use different host dispatch paths. In particular, these timings include the cost of launching a fused kernel versus separate operations. They cannot isolate Tensor Core performance.')
    fails=[[r['network'],r['batch'],r['label'],r['status'],r.get('reason','')] for r in rows if r['status']!='passed']
    if fails:
        out.extend(['### Excluded supplemental cases',table(['Shape','Batch','Backend','Status','Reason'],fails)])
    out.extend(['[Mode timings and checks](results/modes.json) · [Validation errors](results/modes_correctness.csv) · '
                '[Status and buffer counts](results/modes_cases.csv) · [Loss traces](results/modes_convergence.csv) · '
                '[FP16 graph](results/graphs/fp16_kernel.png)',
                '### Figure guide',
                'The README placeholders correspond to the following PNG files. Each also has an SVG version.',
                ' · '.join('['+s.replace('_',' ')+'](results/graphs/'+s+'.png)' for s in
                    ('heatmap_inference','heatmap_train','fp32_inference','fp32_latency','fp32_train','fp32_infer_gflops','fp32_compute',
                     'fp32_memory','fp32_loss','fp32_scaling','fp16_kernel'))])
    return '\n\n'.join(out)


def mode_plots(index):
    from graphs import DEST, Figure, panel, panels
    primary=[r for r in index.values() if r['label'] in ('noMlp','PyTorch')]
    for file,title,unit,op,metric in [
            ('fp32_inference','Inference throughput','Samples/s','inference','samples_s'),
            ('fp32_train','Adam training latency','Full step in ms','train','median_ms'),
            ('fp32_compute','Training performance','Effective GFLOP/s','train','gflops')]:
        panels(primary,file,title,unit,lambda r:[(r['batch'],r['metrics'][op][metric])])
    panels(primary,'fp32_memory','Peak buffer memory','MiB   •   Large noMlp capacity 8,192',
           lambda r:[(r['batch'],r['peak']/2**20)])
    panels(primary,'fp32_loss','Loss by training time','Adam   •   Batch 256   •   Half squared error per sample',
           lambda r:[(t,loss) for i,t,loss in r.get('loss',[])],'time')
    panels(primary,'fp32_latency','Inference latency','Milliseconds',
           lambda r:[(r['batch'],r['metrics']['inference']['median_ms'])])
    panels(primary,'fp32_infer_gflops','Inference performance','Effective GFLOP/s',
           lambda r:[(r['batch'],r['metrics']['inference']['gflops'])])
    f=Figure('FP32 scaling at batch 4,096','Dense parameters including biases   •   Logarithmic axes   •   Eager PyTorch',h=650)
    f.legend({'noMlp','PyTorch'})
    for j,(op,title) in enumerate([('inference','Inference (samples/s)'),('train','Adam training (samples/s)')]):
        s=defaultdict(list)
        for r in primary:
            if r['batch']==4096:
                s[r['label'],False].append((r['parameters'],r['metrics'][op]['samples_s']))
        panel(f,(110+j*690,218,570,307),title,s,'params')
    f.text(720,590,'Parameter count',18,True,anchor='m')
    f.save(DEST/'fp32_scaling')
    mixed=[r for r in index.values() if r['key'] in ('fused','half')]
    if not mixed: return
    f=Figure('FP16 inference   /   bias-free MLP','16 inputs and outputs   •   Two hidden layers   •   Width 64 solid / 128 dashed   •   No FP32 ratios',h=650)
    f.legend({r['label'] for r in mixed})
    for j,(k,title) in enumerate([('median_us','Latency (µs)'),('samples_s','Throughput (samples/s)')]):
        s=defaultdict(list)
        for r in mixed:
            s[r['label'],r['network']=='Uniform128'].append((r['batch'],r['metrics']['inference'][k]))
        panel(f,(110+j*690,218,570,307),title,s,'half')
    f.text(720,590,'Batch size   ·   k = 1,024 samples',18,True,anchor='m')
    f.save(DEST/'fp16_kernel')
