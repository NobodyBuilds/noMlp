"""Derived comparisons use only identical workloads and the observed distributions."""
from statistics import median


def compare(index,table,ratio):
    lines=[]
    for op,workload,a,b in [
            ('inference','Inference','noMlp','PyTorch'),
            ('inference','Inference','noMlp','tiny-nn'),
            ('inference','Inference','noMlp','Dual-Backend-MLP'),
            ('train','Adam','noMlp','PyTorch'),
            ('train','SGD','tiny-nn','PyTorch SGD'),
            ('inference_burst','Inference burst','noMlp','PyTorch'),
            ('train_burst','Adam burst','noMlp','PyTorch')]:
        ratios=[]
        for (net,batch,label),row in index.items():
            if label!=a or op not in row['metrics']:
                continue
            other=index.get((net,batch,b))
            if not other or op not in other['metrics']:
                continue
            ratios.append(other['metrics'][op]['median_ms']/row['metrics'][op]['median_ms'])
        if ratios:
            lines.append([workload,a,b,len(ratios),sum(v>1 for v in ratios),
                          ratio(median(ratios)),ratio(min(ratios)),ratio(max(ratios))])
    return table(['Workload','Candidate','Control','Pairs','Candidate wins','Median','Min','Max'],lines)


def variation(index,table,ratio):
    lines=[]
    for name in sorted(set(r['label'] for r in index.values())):
        for op in ('inference','train'):
            samples=[r['metrics'][op] for r in index.values() if r['label']==name and op in r['metrics']]
            if samples:
                jitter=[m['p95_ms']/m['median_ms'] for m in samples]
                lines.append([name,op,len(samples),ratio(median(jitter)),ratio(max(jitter))])
    return table(['Run','Operation','Cases','Median p95 / p50','Worst p95 / p50'],lines)
