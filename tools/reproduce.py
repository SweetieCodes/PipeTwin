"""One CPU command: raw inputs, native models, final CSV, priorities and uncertainty."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    output=args.output or ROOT/'artifacts'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output=output.resolve()
    if output.exists(): raise SystemExit('Output directory must be new')
    output.mkdir(parents=True)
    phases=[('raw_native_models',['-m','pipetwin.upstream','--output',str(output/'upstream')]),
            ('final_csv',['-m','pipetwin','--source-dir',str(output/'upstream'),'--output',str(output/'submission'),'--publish']),
            ('inspection_priority',['-m','pipetwin.priority','--result',str(output/'submission/result.csv'),'--output',str(output/'submission')]),
            ('scenario_uncertainty',['-m','pipetwin.uncertainty','--source-dir',str(output/'upstream'),'--output',str(output/'submission')])]
    elapsed={}
    for name,argv in phases:
        start=time.perf_counter()
        subprocess.run([sys.executable,*argv],cwd=ROOT,check=True)
        elapsed[name]=time.perf_counter()-start
    (output/'runtime.json').write_text(json.dumps({'device':'cpu','seconds':elapsed,'total_seconds':sum(elapsed.values())},indent=2)+'\n',encoding='utf8')
    print('Verified final result:',ROOT/'result.csv')
    print('Replay, inspection priorities and uncertainty:',output/'submission')
    print('Total seconds:',round(sum(elapsed.values()),2))


if __name__=='__main__': main()
