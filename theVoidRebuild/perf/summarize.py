"""Summarize exported native XCTest metrics; missing metrics are not a passing budget."""
import argparse, json, statistics
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('metrics', type=Path)
p.add_argument('--enforce-zero-hitches', action='store_true')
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
    if len(scroll_tests) != 2 or hitch_tests != scroll_tests:
        raise SystemExit('SCROLL NOT VERIFIED: missing native hitch metrics for one or both timeline views')
    if failed:
        raise SystemExit('SCROLL BUDGET FAILED: native XCTest observed nonzero hitches; see measurements above')
