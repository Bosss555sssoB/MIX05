"""Recompute the evidence in a recorded 18-process benchmark, using the standard library."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
MODES = ('raw', 'mix', 'q12')
METRICS = ('peak_footprint', 'peak_rss', 'tokens_per_second', 'first_seconds', 'load_and_sha_ns')
FLOOR = 17.538672429699194


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inspect(directory):
    root = Path(directory)
    plan = read(root/'plan.json')
    runs = read(root/'runs.json')
    summary = read(root/'summary.json')
    spec = read(HERE/'plan.json')
    require(sha(root/'runs.json') == summary['runs'] and sha(root/'plan.json') == summary['plan'],
            'Changed log or plan')
    for key in ('model','revision','prompts','shards','formats','orders','expected_logits','expected_tokens','cpu_prefix'):
        require(plan[key] == spec[key], f'Unexpected {key}')
    require(len(runs) == 18 and len({r['process'] for r in runs}) == 18, 'Need 18 independent processes')
    require(len({tuple(t for p in r['prompts'] for t in p['all_steps_ns']) for r in runs}) == 18,
            'Repeated timing trace')
    expected = [(i,m) for i,o in enumerate(itertools.permutations(MODES),1) for m in o]
    require([(r['pair'],r['mode']) for r in runs] == expected, 'Unexpected run order')
    require(runs[0]['cmp'] is None and all(r['cmp']==0 for r in runs[1:]) and summary['cmp_count']==17,
            'FP32 byte comparison failed')
    groups = {name:[] for name in MODES}
    for r in runs:
        mode = r['mode']
        size = spec['formats'][mode]['bytes']
        require(r['model_bytes']==size and r['fully_resident'] is True and r['resident_checks']==[size]*3,
                'Model residency failed')
        require(r['logit_sha256']==spec['expected_logits'] and r['logit_count']==36464640
                and r['decode_steps']==200 and r['positions']==240, 'Logits or count changed')
        require(len(r['prompts'])==2 and r['cpu_first_tokens_equal'], 'Prompt or CPU check failed')
        first, elapsed, steps = 0, 0, 0
        checkpoints = [0]
        for j,p in enumerate(r['prompts']):
            prompt = spec['prompts'][j]
            require(p['ids']==prompt['ids'] and p['prompt']==prompt['text'], 'Prompt changed')
            require(p['output']==spec['expected_tokens'][j] and p['output'][:17]==spec['cpu_prefix'][j],
                    'Different tokens')
            require(p['logit_sha256']==runs[0]['prompts'][j]['logit_sha256'], 'Per-prompt logits changed')
            n = len(p['ids'])
            times = p['all_steps_ns']
            require(len(times)==n+len(p['output'])-1 and all(type(t) is int and t>0 for t in times),
                    'Bad timing vector')
            require(sum(times[:n])==p['first_ns'] and times[n:]==p['decode_ns'], 'Bad timing split')
            first += p['first_ns']
            elapsed += sum(p['decode_ns'])
            steps += len(p['decode_ns'])
            checkpoints.append(checkpoints[-1]+len(times))
        require(steps==200 and checkpoints[-1]==240 and r['load_and_sha_ns']>0, 'Short run')
        require(math.isclose(steps*1e9/elapsed,r['tokens_per_second'],rel_tol=1e-12)
                and r['first_seconds']==first/1e9 and r['decode_seconds']==elapsed/1e9, 'Incorrect rate')
        require(len(r['meters'])==len(r['metal'])==3, 'Missing memory data')
        for meter,gpu,pos in zip(r['meters'],r['metal'],checkpoints):
            require(gpu['batches']==pos and gpu['dispatches']==pos*506 and meter['unified']==1, 'GPU trace')
            require(gpu['device']==runs[0]['metal'][0]['device'], 'Hardware changed')
            for k in METRICS[:2]:
                require(r[k]>=meter[k]>=meter[k[5:]]>0, 'Invalid peak')
        require(r['peak_footprint']==max(m['peak_footprint'] for m in r['meters'])
                and r['peak_rss']>=size, 'Bad peak')
        groups[mode].append(r)
    med = {m:{k:statistics.median(r[k] for r in g) for k in METRICS} for m,g in groups.items()}
    require(med==summary['medians'], 'Median mismatch')
    saved = {k:1-med['mix'][k]/med['raw'][k] for k in METRICS[:2]}
    require(saved==summary['savings'], 'Savings mismatch')
    paired = {k:[v['tokens_per_second']/b['tokens_per_second'] for v,b in zip(groups['mix'],groups[k])]
              for k in ('raw','q12')}
    wins = {k:sum(r>=1 for r in ratios) for k,ratios in paired.items()}
    memory = all(20*med['mix'][k]<13*med['raw'][k] for k in METRICS[:2])
    require(wins==summary['wins'] and memory==summary['above_35_both_medians'], 'Decision mismatch')
    rates = {k:med['mix']['tokens_per_second']/med[k]['tokens_per_second']-1 for k in ('raw','q12')}
    require(rates['raw']==summary['vs_raw'] and rates['q12']==summary['vs_g12'], 'Wrong speedup')
    full = memory and min(wins.values())==6 and med['mix']['tokens_per_second']>=FLOOR
    rejects = root/'rejects.jsonl'
    skipped = rejects.read_text().splitlines() if rejects.exists() else []
    for line in skipped:
        rec = json.loads(line)
        require('weight pages unavailable' in rec.get('error','') or
                (rec.get('fully_resident') is False and rec['resident_checks'] != [rec['model_bytes']]*3),
                'Unexpected rejection')
    per_pair = []
    for i,(r,m,q) in enumerate(zip(*(groups[k] for k in MODES)),1):
        per_pair.append([i, *[100*(1-m[k]/r[k]) for k in METRICS[:2]],
                         *[v['tokens_per_second'] for v in (r,m,q)]])
    return dict(medians=med, saved=saved, rates=rates, wins=wins, paired=paired, rows=per_pair,
                memory=memory, full=full, rejected=len(skipped), device=runs[0]['metal'][0]['device'])


def inspect_chat(path):
    records = [json.loads(s) for s in Path(path).read_text().splitlines()]
    spec = read(HERE/'plan.json')
    order = [(i+1,mode) for i in range(3) for mode in MODES[i:]+MODES[:i]]
    require([(r['round'],r['mode']) for r in records]==order, 'Incomplete chat run')
    require(len({r['stdout_sha256'] for r in records})==1, 'Chat responses differ')
    for r in records:
        size = spec['formats'][r['mode']]['bytes']
        require(r['model_bytes']==size and r['resident'] and r['resident_checks']==[size,size],
                'Chat residency failed')
        require(r['batches']==96 and r['dispatches']==96*506 and r['input_tokens']==23
                and r['output_tokens']==74 and r['decode_steps']==73, 'Unexpected chat length')
        require(r['wall_seconds']>=r['decode_seconds']+r['first_seconds']>0 and
                math.isclose(r['tokens_per_second'],73/r['decode_seconds'],rel_tol=1e-12),
                'Unexpected chat timings')
        for k in METRICS[:2]:
            require(r[k]>=r[k[5:]]>0 and r[k]>=size, 'Bad chat peak')
    return {m:{k:statistics.median(r[k] for r in records if r['mode']==m)
            for k in (*METRICS[:3],'wall_seconds')} for m in MODES}


def report(directory):
    data = inspect(directory)
    print(f"{data['device']} · 18 accepted processes · {data['rejected']} residency exclusions")
    print("Match recorded for all 36,464,640 FP32 logits per process and all 202 generated tokens.")
    labels = {'raw':'BF16', 'mix':'MIX05', 'q12':'12-bit reference'}
    print("The 12-bit reference stores exceptions separately for exact reconstruction.")
    print("Round   Peak savings    RSS saved    BF16   MIX05  12-bit   (tokens/s)")
    for i,physical,rss,raw,mix,q12 in data['rows']:
        print(f"{i:>3}      {physical:8.4f}%   {rss:8.4f}%    {raw:6.2f}  {mix:6.2f}  {q12:6.2f}")
    print('Reduction from median peaks')
    for key,v in data['saved'].items():
        print(f'  {key} {100*v:.4f}%')
    for key,v in data['rates'].items():
        print(f"Median throughput change vs {labels[key]} {v:+.2%} ({data['wins'][key]}/6 at least as fast)")
    print("Both memory medians strictly above 35% savings",data['memory'])
    print("Joint memory and speed target met against both baselines",data['full'])


    if (Path(directory)/'interactive-excluded.jsonl').exists():
        print('Interactive series excluded. One BF16 run failed a residency check.')
    for filename, title in [('chat.jsonl','Single prompt'),('interactive.jsonl','Interactive mode')]:
        chat = Path(directory)/filename
        if not chat.exists():
            continue
        med = inspect_chat(chat)
        print(title,"· 9 processes · one fixed English prompt")
        for mode, metrics in med.items():
            print(f"  {labels[mode]:<16}  {metrics['peak_footprint']/1e9:.3f} GB peak  "
                  f"{metrics['tokens_per_second']:.2f} tokens/s  {metrics['wall_seconds']:.2f} s total")
        for key in METRICS[:3]:
            print(f"Chat {key} change vs raw {med['mix'][key]/med['raw'][key]-1:+.4%}")


if __name__ == '__main__':
    import sys
    report(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'benchmarks'/'m4')
