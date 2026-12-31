"""Recreate the README figure from the logged medians with the Python standard library."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
runs = json.loads((root/'benchmarks/m4/runs.json').read_text())
assert len(runs)==18
modes = [('raw','Raw BF16','#a8bad4'),('mix','MIX05','#59e2bc'),('q12','G12','#8daaff')]
parts=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 374" role="img" aria-labelledby="title detail">
<title id="title">MIX05 on Apple M4</title>
<desc id="detail">Peak physical memory and decode rates across six full runs of each format. MIX05 uses the least memory. G12 generates the most tokens per second.</desc>
<rect width="980" height="374" rx="18" fill="#0c1a2c"/>
<g font-family="system-ui, -apple-system, sans-serif" fill="#edf5ff">''']
def label(x,y,s,size=18,color='#edf5ff',weight=500,anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')
def bar(x,y,w,c):
    parts.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="15" rx="5" fill="{c}"/>')
label(35,47,'Qwen2.5-3B-Instruct',26,weight=700)
label(945,46,'Apple M4   /   18 runs',18,'#c7d6ee',550,'end')
parts.append('<path d="M35 72H945 M35 305H945" stroke="#30455b"/>')
for x,name,desc in ((182,'Peak footprint','GB · lower is better'),(585,'Decode speed','tokens/s · higher is better')):
    label(x,109,name,21,weight=650)
    label(x,133,desc,16,'#aec2dc')
for i,(k,name,col) in enumerate(modes):
    y=175+51*i
    label(35,y+5,name,20,col,650)
    rows=[r for r in runs if r['mode']==k]
    assert len(rows)==6
    memory=median(v['peak_footprint'] for v in rows)/1e9
    tps=median(v['tokens_per_second'] for v in rows)
    for x,val,top,digits in [(182,memory,7,3),(585,tps,20,2)]:
        bar(x,y-10,265,'#20364e')
        bar(x,y-10,265*val/top,col)
        label(x+350,y+5,f'{val:.{digits}f}',20,col,650,'end')
label(35,346,'Medians of 6 runs per format   ·   200 timed steps per run   ·   All 202 tokens matched',18,'#bfd0e6')
parts.append('</g></svg>')
(root/'docs/m4.svg').write_text('\n'.join(parts)+'\n')
