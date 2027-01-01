"""Aggregate saved raw results. No access to model or corpus required."""
from pathlib import Path
from collections import Counter
import numpy as np
import json,sys,csv

root=Path(sys.argv[1])
def get(k):
    return json.loads((root/(k+'.json')).read_text())
def mean(v):return np.mean(v,axis=0).tolist()
def pct(a):return round(100*mean(a),2)
def rate(r,field):return pct([x[field] for x in r])
def summarize(arm):
    def series(key,suffix=''):
        return [get(key+arm+str(i)+suffix) for i in (541,542,543)]
    def flat(k,suf=''):return sum(series(k,suf),[])
    ret={}
    for role,col,j in [('first','a',0),('second','b',1)]:
        ss=[[r for r in d[role] if r['a']!=r['b']] for d in series('joint')]
        z=sum(ss,[])
        ret[role]=dict(n=len(z),probe=pct([r['probe'][j] for r in z]),
            gen=pct([r['pred'][:3]==r[col] for r in z]),
            gen_seed=[pct([r['pred'][:3]==r[col] for r in group]) for group in ss],
            probe_seed=[pct([r['probe'][j] for r in group]) for group in ss])
    if arm=='R':return ret
    lm=series('language')
    ret['lm']={k:{m:mean([z[k][m] for z in lm]) for m in ('top1','top5','bpc')} for k in lm[0]}
    ret['synth_bpc']=mean([z['bpc'] for z in series('synth')])
    for step in [0,100000,1000000,10000000]:
        if arm=='E' and step==0:continue
        data=series('memory','_'+str(step))
        ret[str(step)]={name:{k:mean([m[name]['both'][k] for m in data]) for k in ('ridge','cos','index','shuffle')} for name in data[0]}
    ret['novel_o']={k:mean([v['both'][k] for z in series('hidden') for v in z.values()]) for k in ('ridge','cos','index','shuffle')}
    for key in ('common','extra'):
        z=flat(key)
        ret[key]={}
        for style in ('match','fact','query','both'):
            ret[key][style]=[rate([r for r in z if r['style']==style and r['kind']==kind and (role==2 or r['role']==role)],'ok')
                            for kind,role in [('single',2),('double',0),('double',1)]]
    ret['recall']={}
    for style in ['seen','paraphrase']:
        z=[v for v in flat('recall','_10000000') if v['style']==style]
        assert len(z)==3072
        q=[all(r['exact'] for r in z[i:i+4]) for i in range(0,len(z),4)]
        ret['recall'][style]={k:rate(z,k) for k in ['exact','first_ok','period','copy_first','copy_last','last10']}
        ret['recall'][style].update(quartets=sum(q),role=[rate([r for r in z if r['role']==j],'exact') for j in [0,1]],
            gap={str(g):rate([r for r in z if r['gap']==g],'exact') for g in sorted(set(r['gap'] for r in z))})
    dialogue=series('dialogue','_10000000')
    one=sum([r['single'] for r in dialogue],[])
    two=sum([r['two'] for r in dialogue],[])
    ret['chat']={k:[sum(r[k] for r in one),sum(r['first'][k] for r in two),sum(r['second'][k] for r in two)] for k in ('strict','content','mention')}
    ret['generation']={}
    for temp in [0,.7,1.]:
        rows=[r for r in flat('gen','_10000000') if r['temp']==temp]
        ret['generation'][temp]=dict(lex=rate(rows,'lex'),rep4=rate(rows,'rep4'),longest=mean([v['longest'] for v in rows]),max_match=max(v['longest'] for v in rows),stops=Counter(v['stop'] for v in rows),batch_char_s=sum(len(v['text']) for v in rows)*20/sum(v['seconds20'] for v in rows))
    return ret

out={arm:summarize(arm) for arm in 'DER'}
out['ngram']={k:mean([get('ngram'+str(i))[k] for i in (541,542,543)]) for k in ('alice_val','alice_heldout','sherlock_ch1','sherlock_ch2')}
(root/'summary.json').write_text(json.dumps(out,indent=2))
for arm in 'DER':
    r=out[arm]
    print(arm,r['first'],r['second'])
    if arm=='R':continue
    print('language:',[(k,round(v['bpc'],3),round(v['top1'],3)) for k,v in r['lm'].items()])
    print(r['recall'],r['chat'],r['common'],r['extra'],r['generation'][0])
    for k in ['original','fresh']:print(k,np.round(r['10000000'][k]['ridge'],3),np.round(r['10000000'][k]['index'],3))
print(out['ngram'])
