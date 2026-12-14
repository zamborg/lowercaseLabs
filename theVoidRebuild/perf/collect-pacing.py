#!/usr/bin/env python3
"""Copy fresh per-mode pacing artifacts; never mistake an old file for a passing run."""
import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--sim-id',required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--since',type=float,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
container=subprocess.run(['xcrun','simctl','get_app_container',a.sim_id,'com.lowercaselabs.void','data'],check=True,text=True,capture_output=True).stdout.strip()
for mode in ['rows','timeOfDay']:
    source=Path(container)/'Library/Application Support'/f'ScrollMeasurement-{mode}.json'
    assert source.exists() and source.stat().st_mtime>=a.since, f'Missing fresh pacing artifact for {mode}'
    value=json.loads(source.read_text())
    assert value['mode']==mode and value['totalIntervals']>0 and value['thresholdMultiplier']==1.5
    (a.out/f'{mode}.json').write_text(json.dumps(value,indent=2,sort_keys=True))
    print(f"CADISPLAYLINK_PROXY mode={mode} late={value['lateIntervals']}/{value['totalIntervals']} max_ms={value['maxIntervalMS']:.3f} target_ms={value['targetMinMS']:.3f}...{value['targetMaxMS']:.3f}")
