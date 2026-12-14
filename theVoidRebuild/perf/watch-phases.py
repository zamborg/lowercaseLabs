#!/usr/bin/env python3
"""Collect test-only app phase files during an XCUI launch run, without modifying it."""
import argparse, json, signal, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--sim-id', required=True)
p.add_argument('--out', type=Path, required=True)
a=p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
started=time.time(); seen=set(); running=True; artifact=None; refresh=0
def stop(*_):
    global running
    running=False
signal.signal(signal.SIGTERM, stop)
while running:
    if time.monotonic() >= refresh:
        result=subprocess.run(['xcrun','simctl','get_app_container',a.sim_id,'com.lowercaselabs.void','data'],capture_output=True,text=True)
        if result.returncode==0:
            artifact=Path(result.stdout.strip())/'Library/Application Support/LaunchMeasurement.json'
        refresh=time.monotonic()+2
    if artifact and artifact.exists():
        try:
            value=json.loads(artifact.read_text())
            if value['processStartEpoch'] >= started and value['pid'] not in seen:
                seen.add(value['pid']); value['source']='XCUI'
                (a.out/f"{len(seen):02d}-{value['pid']}.json").write_text(json.dumps(value,indent=2,sort_keys=True))
        except (OSError,ValueError,KeyError): pass
    time.sleep(0.05)
