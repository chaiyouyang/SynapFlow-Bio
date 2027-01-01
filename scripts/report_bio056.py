"""Summarize paired results with the Python standard library."""
from pathlib import Path
from statistics import mean
import json,sys

def summarize(root):
    seeds=(541,542,543)
    def load(name):
        return [json.loads((root/str(seed)/(name+'.json')).read_text()) for seed in seeds]
    s,e,t=map(load,['summary','extra','transfer'])
    def pool(rows):
        return {k:round(100*mean(r[k] for r in rows),3) for k in rows[0]}
    result={}
    for style in ('same','query','fact','lead','long','balanced'):
        result[style]={k:pool([r[style][k] for r in s]) for k in s[0][style]}
        if style in e[0]:result[style]['learned_decay']=pool([r[style] for r in e])
    result['transfer']={k:{a:pool([r[k][a] for r in t]) for a in ('model','copy')} for k in t[0]}
    result['max_stream_error']=max(v for r in e for k,v in r.items() if k.startswith('stream_error_'))
    result['paired_quartet_counts']=[[round(256*r['same'][str(j)]['quartet']) for j in range(5)] for r in s]
    result['probe_exact_pct']={k:{role:[round(100*mean(r['probe'][k][role][p][3] for r in s),3)
                          for p in range(3)] for role in ('0','1')} for k in s[0]['probe']}
    return result

if __name__=='__main__':
    root=Path(sys.argv[1])
    report=summarize(root)
    (root/'aggregate.json').write_text(json.dumps(report,indent=2))
    print(report['same']['learned_decay'],report['max_stream_error'])
    for k,v in report['transfer'].items():print(k,v['model']['exact'],v['model']['quartet'],v['copy']['exact'])
