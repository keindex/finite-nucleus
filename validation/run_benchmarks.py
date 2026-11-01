#!/usr/bin/env python3
"""Re-run the delivered literature checks using this package's entry point."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--workers', type=int, default=2)
args = parser.parse_args()
if args.workers < 1:
    parser.error('--workers must be positive')
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    parser.error('use a new, empty output directory')
cases = [row['case'] for row in json.loads((ROOT/'validation/references.json').read_text())]
cases += [row['case'] for row in json.loads((ROOT/'validation/rh_references.json').read_text())]
cases += ['PKO2_O16_rh','PKO1_O16_zero_pairing','DD-ME2_O18_tmr']
cases += ['FSUGOLD_O18_rhb','DD-LZ1_O18_rhb']

def run(case):
    config = json.loads((ROOT/f'examples/{case}.json').read_text())
    config['output']['directory'] = str(out/case)
    config['solver']['threads'] = 1
    config['solver']['fock_outer_workers'] = 1
    path = out/f'{case}.json'
    path.write_text(json.dumps(config,indent=2)+'\n')
    start = time.monotonic()
    with (out/f'{case}.console.log').open('w') as f:
        process = subprocess.run([sys.executable,str(ROOT/'run.py'),str(path)],stdout=f,stderr=subprocess.STDOUT)
    return dict(case=case,exit_code=process.returncode,seconds=time.monotonic()-start)

with ThreadPoolExecutor(max_workers=args.workers) as pool:
    rows=list(pool.map(run,cases))
(out/'batch_status.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
if any(r['exit_code'] for r in rows):sys.exit(1)
subprocess.run([sys.executable,str(ROOT/'validation/report.py'),'--results',str(out),'--destination',str(out)],check=True)
subprocess.run([sys.executable,str(ROOT/'validation/rh_report.py'),'--results',str(out),'--destination',str(out)],check=True)
