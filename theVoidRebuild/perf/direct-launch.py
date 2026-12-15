#!/usr/bin/env python3
"""Measure an already-built app through simctl, with no XCTest/XCUI attached."""
import argparse, json, os, re, statistics, subprocess, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--app', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--bundle', default='com.lowercaselabs.void')
p.add_argument('--sim', default=os.environ.get('VOID_SIM', 'Void Sol'))
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
def run(*args, check=True):
    return subprocess.run(['xcrun', 'simctl', *args], check=check, text=True, capture_output=True).stdout.strip()
devices = json.loads(run('list', 'devices', 'available', '--json'))['devices']
matches = [d for group in devices.values() for d in group if d['name'] == a.sim]
assert len(matches) == 1, 'Use one uniquely named dedicated simulator'
sim = matches[0]['udid']
assert a.app.is_dir(), 'Build this exact configuration before measuring; never run a stale binary'
run('shutdown', sim, check=False)
run('boot', sim)
run('bootstatus', sim, '-b')
run('install', sim, str(a.app.resolve()))
container = Path(run('get_app_container', sim, a.bundle, 'data'))
artifact = container / 'Library/Application Support/LaunchMeasurement.json'
measurements = []
for i in range(6):
    run('terminate', sim, a.bundle, check=False)
    artifact.unlink(missing_ok=True)
    result = run('launch', sim, a.bundle, '-measureLaunch')
    pid = int(result.rsplit(':', 1)[1].strip())
    deadline = time.monotonic() + 15
    value = None
    while time.monotonic() < deadline:
        if artifact.exists():
            candidate = json.loads(artifact.read_text())
            if candidate['pid'] == pid:
                value = candidate
                break
        time.sleep(0.05)
    assert value is not None, f'No fresh InputReady measurement for pid {pid}'
    assert 'input.ready' in value['phasesMS'], 'No calm input.ready event recorded'
    assert 'keyboard.didShow' not in value['phasesMS'], 'Calm launch must not open the software keyboard'
    label = 'cold-after-simulator-reboot' if i == 0 else f'warm-{i}'
    value.update(source='simctl-no-XCUI', simulator=a.sim, run=label)
    (a.out / (label + '.json')).write_text(json.dumps(value, indent=2, sort_keys=True))
    measurements.append(value)
    print(label, f"{value['readyMS']:.3f} ms", flush=True)
run('terminate', sim, a.bundle, check=False)
warm = measurements[1:]
print('DIRECT_LAUNCH_EVIDENCE', measurements[0]['configuration'], 'cold_ms=', measurements[0]['readyMS'],
      'warm5_median_ms=', statistics.median(v['readyMS'] for v in warm), flush=True)
order = ['main', 'app.delegate.start', 'engine.init.start', 'store.open.start', 'store.open.end', 'seed.start', 'seed.end',
         'engine.init.end', 'app.body', 'view.didLoad', 'view.didAppear', 'focus.request', 'frame.firstTick', 'keyboard.willShow', 'keyboard.didShow', 'input.ready']
print('| Phase since kernel process start | Cold ms | Warm5 median ms |')
print('| --- | ---: | ---: |')
for key in order:
    values = [v['phasesMS'][key] for v in warm if key in v['phasesMS']]
    cold = measurements[0]['phasesMS'].get(key)
    if values and cold is not None:
        print(f'| {key} | {cold:.3f} | {statistics.median(values):.3f} |')
