"""Summarize exported native XCTest metrics; missing metrics are not a passing budget."""
import argparse, json, statistics
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('metrics', type=Path)
p.add_argument('--enforce-zero-hitches', action='store_true')
p.add_argument('--pacing-dir', type=Path)
a = p.parse_args()
data = json.loads(a.metrics.read_text())
failed = False
print('| Test | Native metric | Mean | Min | Max | Unit |')
print('| --- | --- | ---: | ---: | ---: | --- |')
scroll_tests = set()
hitch_tests = set()
for test in data:
    name = test['testIdentifier'].replace('PerfTests/', '').replace('()', '')
    scrolling = name.startswith('testScroll')
    if scrolling:
        scroll_tests.add(name)
    for run in test.get('testRuns', []):
        for metric in run.get('metrics', []):
            values = metric.get('measurements', [])
            if not values:
                continue
            label = metric['displayName']
            print(f"| {name} | {label} | {statistics.mean(values):.6f} | {min(values):.6f} | {max(values):.6f} | {metric.get('unitOfMeasurement','')} |")
            if scrolling and ('hitch' in label.lower() or 'hitch' in metric.get('identifier', '').lower()):
                hitch_tests.add(name)
                if any(value > 0 for value in values):
                    failed = True
if a.enforce_zero_hitches:
    if len(scroll_tests) != 2:
        raise SystemExit('SCROLL NOT VERIFIED: missing native duration metrics for one or both timeline views')
    if hitch_tests != scroll_tests:
        if not a.pacing_dir:
            raise SystemExit('SCROLL NOT VERIFIED: missing native hitch metrics for one or both timeline views')
        print('Native hitch metrics absent. Using explicitly labelled CADisplayLink callback-pacing proxy; GPU presentation is unverified.')
        for mode in ['rows','timeOfDay']:
            path=a.pacing_dir/f'{mode}.json'
            if not path.exists():
                raise SystemExit(f'SCROLL NOT VERIFIED: missing callback-pacing artifact for {mode}')
            value=json.loads(path.read_text())
            if value.get('source')!='CADisplayLink-active-scroll-phase-proxy' or value.get('totalIntervals',0)<=0 or value.get('thresholdMultiplier')!=1.5:
                raise SystemExit(f'SCROLL NOT VERIFIED: invalid callback-pacing artifact for {mode}')
            print(f"CADisplayLink proxy {mode}: late={value['lateIntervals']}/{value['totalIntervals']}; max_ms={value['maxIntervalMS']:.3f}; target_ms={value['targetMinMS']:.3f}...{value['targetMaxMS']:.3f}")
            if value['lateIntervals']>0:
                failed=True
    if failed:
        raise SystemExit('SCROLL BUDGET FAILED: nonzero native hitches or late callback intervals; see explicitly labelled measurements above')
