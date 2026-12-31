"""Run all six orderings in fresh processes. No fast-run selection."""
from pathlib import Path
import argparse, datetime, hashlib, itertools, json, statistics, subprocess, sys, tempfile, time, platform, os

HERE = Path(__file__).resolve().parent
MODES = ('raw','mix','q12')
METRICS = ('peak_footprint','peak_rss','tokens_per_second','first_seconds','load_and_sha_ns')
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(p, data):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)
def check(test,msg):
    if not test:
        raise ValueError(msg)
def sources():
    files = ['trials.py','protocol.json','meter.hpp','setup.hpp']
    for prefix in ('','control/'):
        files.extend(prefix+k for k in ('whole.dylib','whole.metal','whole.mm','one.py','bridge.hpp','graph.hpp'))
    return {f:sha(HERE/f) for f in files}
def once(folder, planfile, plan, i, name, path):
    prog = (HERE if name=='mix' else HERE/'control')/'one.py'
    cmd = [sys.executable,'-I','-B',prog,folder,planfile,name,path]
    p = subprocess.run(cmd,capture_output=True,text=True,timeout=420)
    if p.returncode:
        if 'weight pages unavailable' in p.stderr:
            return dict(pair=i,mode=name,error=p.stderr.splitlines()[-1])
        raise RuntimeError(p.stderr[-2000:] or 'runner failed')
    r = json.loads(p.stdout)
    rows = [json.loads(s) for s in p.stderr.splitlines() if s.startswith('{')]
    m = [v for v in rows if 'peak_footprint' in v]
    gpu = [v for v in rows if 'batches' in v]
    check(len(m)==len(gpu)==3 and all(a['unified']==1 for a in m),'memory trace')
    check(r['mode']==name and r['model_bytes']==plan['formats'][name]['bytes'],'format')
    check(gpu[-1]['dispatches']==506*240 and gpu[-1]['batches']==240,'graph')
    check(r['positions']==240 and r['decode_steps']==200 and r['logit_count']==36464640,'position count')
    check(path.stat().st_size==4*r['logit_count'] and sha(path)==r['logit_sha256']==plan['expected_logits'],'FP32 mismatch')
    check([s['output'] for s in r['prompts']]==plan['expected_tokens'],'generated token mismatch')
    prefix = [s['output'][:17] for s in r['prompts']]==plan['cpu_prefix']
    check(prefix,'CPU token mismatch')
    r.update(pair=i,meters=m,metal=gpu,peak_footprint=max(x['peak_footprint'] for x in m),cpu_first_tokens_equal=prefix)
    return r
def summarize(planfile, result, runs):
    groups = {k:[v for v in runs if v['mode']==k] for k in MODES}
    med = {k:{f:statistics.median(v[f] for v in arr) for f in METRICS} for k,arr in groups.items()}
    saving = {k:1-med['mix'][k]/med['raw'][k] for k in METRICS[:2]}
    wins = {k:sum(a['tokens_per_second']>=b['tokens_per_second'] for a,b in zip(groups['mix'],groups[k])) for k in ('raw','q12')}
    return dict(plan=sha(planfile),runs=sha(result),cmp_count=sum(v['cmp']==0 for v in runs),medians=med,savings=saving,
                wins=wins,vs_raw=med['mix']['tokens_per_second']/med['raw']['tokens_per_second']-1,
                vs_g12=med['mix']['tokens_per_second']/med['q12']['tokens_per_second']-1,
                above_35_both_medians=all(20*med['mix'][k]<13*med['raw'][k] for k in METRICS[:2]))
def main(folder,dest):
    if not __debug__: raise RuntimeError('Python optimization must be off')
    def stop():
        if any((p/'STOP').exists() for p in (dest,HERE,HERE.parents[2])):
            raise SystemExit('STOP')
    stop()
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/'plan.json'
    result=dest/'runs.json'
    ref=dest/'reference.f32'
    plan=read(HERE/'protocol.json')
    plan.update(sources=sources())
    check(plan['orders']==list(map(list,itertools.permutations(MODES))),'order')
    if file.exists(): check(read(file)==plan,'Changed protocol, choose a new output directory')
    else: save(file,plan)
    order=[(i,m) for i,o in enumerate(plan['orders'],1) for m in o]
    runs=read(result) if result.exists() else []
    check([(v['pair'],v['mode']) for v in runs]==order[:len(runs)],'resumed order')
    if runs and len(runs)<18: check(sha(ref)==plan['expected_logits'],'reference missing')
    for i,mode in order[len(runs):]:
        stop()
        for attempt in range(5):
            if runs or attempt: time.sleep(3)
            stop()
            print(datetime.datetime.now().isoformat(),len(runs)+1,'/ 18',mode,flush=True)
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                out=Path(tmp)/'logits.f32'
                v=once(folder,file,plan,i,mode,out)
                if v.get('fully_resident') and v['resident_checks']==[v['model_bytes']]*3:
                    if runs:
                        subprocess.run(['cmp',ref,out],check=True)
                        v['cmp']=0
                    else:
                        out.replace(ref)
                        v['cmp']=None
                    check(v['process'] not in {r['process'] for r in runs},'reused PID')
                    runs.append(v)
                    save(result,runs)
                    print(i,mode,v['peak_footprint'],v['peak_rss'],v['tokens_per_second'],flush=True)
                    break
                print('Not resident, logging rejection',flush=True)
                with (dest/'rejects.jsonl').open('a') as f: f.write(json.dumps(v)+'\n')
        else: raise RuntimeError('Could not keep weights resident. Free memory and resume.')
    check(plan['sources']==sources(),'changed software')
    summary=summarize(file,result,runs)
    check(len(runs)==18 and summary['cmp_count']==17,'incomplete')
    save(dest/'summary.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('output',type=Path)
    o=p.parse_args()
    main(o.model.resolve(),o.output.resolve())
