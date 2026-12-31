"""Measure the user-facing chat paths separately from the fixed inference benchmark."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODES = ['raw','mix','q12']
FIELDS = ('peak_footprint','peak_rss','tokens_per_second','wall_seconds')


def run(folder, dest, interactive=False):
    from tokenizers import Tokenizer
    plan = json.loads((ROOT/'plan.json').read_bytes())
    prompt = plan['prompts'][1]
    src = folder/'tokenizer.json'
    if hashlib.sha256(src.read_bytes()).hexdigest() != plan['tokenizer_sha256']:
        raise ValueError('Tokenizer mismatch')
    ref = Tokenizer.from_file(str(src)).decode(plan['expected_tokens'][1]).encode()+b'\n'
    stdin = None
    if interactive:
        stdin = (prompt['text']+'\n\n').encode()
        message = b'\nQuestion (blank to exit) > '
        ref = message+ref+message
    results = []
    with dest.open('x') as out:
        for i in range(3):
            for mode in MODES[i:]+MODES[:i]:
                if results:
                    time.sleep(3)
                args = [sys.executable,'-B',ROOT/'mix05.py','--model-dir',folder,'chat',prompt['text'],'--stats',
                        '--format',mode,'--tokens',str(prompt['new_tokens'])]
                if interactive:
                    args.remove(prompt['text'])
                print(f'Round {i+1} {mode}',flush=True)
                start = time.monotonic()
                p = subprocess.run(args,input=stdin,capture_output=True,timeout=420)
                wall = time.monotonic()-start
                if p.returncode:
                    raise RuntimeError(p.stderr.decode())
                if p.stdout != ref:
                    raise ValueError('Chat output diverged from reference')
                meter, gpu, stats = [json.loads(s) for s in p.stderr.splitlines() if s.startswith(b'{')]
                if stats['mode']!=mode or stats['input_tokens']!=len(prompt['ids']) or gpu['batches']!=96:
                    raise ValueError('Unexpected mode or step count')
                full = stats['resident_checks']==[stats['model_bytes']]*2
                row = dict(round=i+1,wall_seconds=wall,stdout_sha256=hashlib.sha256(ref).hexdigest(),
                           resident=full,**meter,**gpu,**stats)
                results.append(row)
                print(json.dumps(row),file=out,flush=True)
                print([row[f] for f in FIELDS],full,flush=True)
    med = {mode:{f:statistics.median(r[f] for r in results if r['mode']==mode)
                 for f in FIELDS} for mode in MODES}
    print(json.dumps(med,indent=2))
    print('Ratios, MIX05 over raw', {k:med['mix'][k]/med['raw'][k] for k in FIELDS})
    print('Fully resident before and after generation',sum(r['resident'] for r in results),'of 9')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=ROOT/'models')
    parser.add_argument('log',type=Path,help='new JSONL file')
    parser.add_argument('--interactive',action='store_true',help='stream one prompt to the interactive session and exit')
    options = parser.parse_args()
    run(options.model_dir.resolve(),options.log,options.interactive)
