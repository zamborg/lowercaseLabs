#!/usr/bin/env python3
"""Compare real kernel-relative phase artifacts from independently run configurations."""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('series',nargs='+',help='LABEL=artifact-directory, one cold plus five warm files')
a=p.parse_args()
series=[]
for entry in a.series:
    label,folder=entry.split('=',1)
    values=[json.loads(f.read_text()) for f in Path(folder).glob('*.json')]
    values.sort(key=lambda x:x['processStartEpoch'])
    assert len(values)>=6,(label,'requires cold+5 warm artifacts')
    # XCUI has one native measurement warmup; use the last five measured launches.
    series.append((label,values[0],values[-5:]))
print('| Phase since process start (ms) | '+' | '.join(s[0] for s in series)+' |')
print('| --- | '+' | '.join('---:' for _ in series)+' |')
def row(label,fn):
    cells=[]
    for _,cold,warm in series:
        result=fn(cold,warm)
        cells.append('—' if result is None else f'{result:.3f}')
    print('| '+label+' | '+' | '.join(cells)+' |')
row('Cold: keyboard ready',lambda c,w:c['readyMS'])
row('Warm5 median: keyboard ready',lambda c,w:statistics.median(v['readyMS'] for v in w))
keys=['main','app.delegate.start','engine.init.start','store.open.start','store.open.end','seed.start','seed.end',
      'engine.init.end','app.body','view.didLoad','view.didAppear','focus.request','frame.firstTick','keyboard.willShow','keyboard.didShow','input.ready']
for key in keys:
    row('Warm: '+key, lambda c,w,k=key:statistics.median([v['phasesMS'][k] for v in w]) if all(k in v['phasesMS'] for v in w) else None)
for label,start,end in [('Store open','store.open.start','store.open.end'),('Engine end → App body','engine.init.end','app.body'),('App body → focus','app.body','focus.request'),('Focus → keyboardWillShow','focus.request','keyboard.willShow'),('Keyboard animation','keyboard.willShow','keyboard.didShow')]:
    row('Warm interval: '+label,lambda c,w,s=start,e=end:statistics.median([v['phasesMS'][e]-v['phasesMS'][s] for v in w]) if all(s in v['phasesMS'] and e in v['phasesMS'] for v in w) else None)
