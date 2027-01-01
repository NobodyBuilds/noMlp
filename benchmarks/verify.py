"""Audit the delivered sweep, joins, numerical gates, file counts and images offline."""
import csv
import json
from math import isclose
from xml.etree import ElementTree
from PIL import Image

from process import ORDER, OUT, summarize


def verify():
    doc=json.loads((OUT/'raw.json').read_text())
    rows=doc['rows']
    index=summarize(rows)
    assert len(rows)==528
    keys={(r['network'],r['batch'],r['key'],r['optimizer']) for r in rows}
    batches=[1,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768]
    for net in ORDER:
        for b in batches:
            if b>{'Medium':16384,'Large':8192}.get(net,32768):
                continue
            for backend,opt in [('torch','Adam'),('native','Adam'),('tiny','SGD'),
                                ('torch','SGD'),('dual','none'),('tcnn','FP16')]:
                assert (net,b,backend,opt) in keys
    with (OUT/'summary.csv').open(encoding='utf8') as f:
        metrics=list(csv.DictReader(f))
    assert len(metrics)==sum(len(r['metrics']) for r in index.values())
    assert len(metrics)==len(json.loads((OUT/'summary.json').read_text()))
    with (OUT/'timings.csv').open(encoding='utf8') as f:
        assert sum(1 for _ in csv.DictReader(f))==sum(int(m['n']) for m in metrics)
    for m in metrics:
        assert m['status']=='passed'
        r=index[m['network'],int(m['batch']),m['label']]
        op=m['operation']
        assert int(m['n']) in (11,31)
        assert isclose(float(m['median_ms']),r['metrics'][op]['median_ms'])
        assert float(m['p5_ms'])<=float(m['median_ms'])<=float(m['p95_ms'])<=float(m['p99_ms'])
        if m['precision']!='FP32':
            assert not m['vs_pytorch'] and not m['vs_nomlp']
        if op.startswith('train') and r['optimizer']=='SGD':
            assert not m['vs_nomlp']
        if r['key']=='native' and m['vs_pytorch']:
            control=index[r['network'],r['batch'],'PyTorch']['metrics'][op]
            assert isclose(float(m['vs_pytorch'])*control['vs_nomlp'],1)
        if r['optimizer'] in ('SGD','Adam'):
            assert set(r['checks'])=={'input','weights','biases','inference','forward','update'}
            if r['batch']==256:
                assert len(r['loss'])==51
    from mode_report import read_modes
    extra=read_modes(doc)
    if extra:
        supplementary=extra['rows']
        joined=summarize(rows+supplementary)
        with (OUT/'modes_summary.csv').open(encoding='utf8') as f:
            added=list(csv.DictReader(f))
        assert len(added)==sum(len(r['metrics']) for r in supplementary if r['status']=='passed')
        assert len(added)==len(json.loads((OUT/'modes_summary.json').read_text()))
        with (OUT/'modes_timings.csv').open(encoding='utf8') as f:
            assert sum(1 for _ in csv.DictReader(f))==sum(int(m['n']) for m in added)
        for m in added:
            r=joined[m['network'],int(m['batch']),m['label']]
            op=m['operation']
            assert isclose(float(m['median_ms']),r['metrics'][op]['median_ms'])
            if r['key']=='graphs':
                assert 'allocated' not in r and 'peak' not in r
            else:
                assert 0<=r['allocated']<=r['peak']
            if r['precision']=='FP16':
                assert not m.get('vs_pytorch') and not m.get('vs_nomlp')
                assert op.startswith('inference') and r['batch']%256==0
                if m.get('vs_torch_half'):
                    other=joined[r['network'],r['batch'],'PyTorch FP16']
                    assert isclose(float(m['vs_torch_half'])*float(m['median_ms']),other['metrics'][op]['median_ms'])
            else:
                assert not m.get('vs_torch_half')
                assert len(r['checks'])==6
        print(f"{len(supplementary)} supplemental cases, {sum(r['status']=='passed' for r in supplementary)} passes, {len(added)} distributions")
    # Ignore manual Explorer duplicates, but require both formats of every generated figure.
    pngs=[p for p in (OUT/'graphs').glob('*.png') if ' - Copy' not in p.stem]
    if extra and any(r['key']=='fused' and r['status']=='passed' for r in supplementary):
        assert {'fp16_kernel','fp32_memory','fp32_train','fp32_inference','fp32_latency',
                'fp32_compute','fp32_infer_gflops','fp32_scaling','fp32_loss'} <= {p.stem for p in pngs}
    if any(r['key']=='native' and 'vs_pytorch' in r['metrics']['train'] for r in index.values()) and any(r.get('loss') for r in index.values()):
        assert len(pngs)>=23
    assert {p.stem for p in pngs}=={s.stem for s in (OUT/'graphs').glob('*.svg') if ' - Copy' not in s.stem}
    for path in pngs:
        root=ElementTree.parse(path.with_suffix('.svg')).getroot()
        with Image.open(path) as img:
            assert img.size==tuple(2*int(root.attrib[k]) for k in ('width','height'))
            img.verify()
    print(f'{len(keys)} cases, {len(index)} verified runs, {len(metrics)} distributions, {len(pngs)} plot pairs')


if __name__=='__main__':
    verify()
