"""R2 factorial transfer tests. Separate heuristic controls from neural predictions."""
from bio056_r2 import P,V,Q,TRAIN,COMBO,render,Reader,SEEDS,cortex
from bio055 import FILL,pair
from eval_bio056 import encode,decode,score
from pathlib import Path
from statistics import mean
import random, sys, json, torch

NEWP=['Last night, ','At noon, ','In May, ','Today, ']
NEWV=['knew','helped','called','thanked']
NEWQ=['Which name came {}? ','Who was mentioned {}? ','Name the {} person. ','The {} person was ']


def suite():
    rng=random.Random(560207)
    result={}
    for i in range(384):
        a,b=pair(rng,True)
        extra=rng.choice(FILL)
        if i%3==0:extra+=rng.choice(FILL[1:])
        u,v,q=TRAIN[i%48]
        cu,cv,cq=COMBO[i%16]
        j=(i//48+i%4)%4
        templates={
          'original':('',V[0],Q[0]),
          'saw':('',V[1],Q[0]),
          'greeted':('',V[2],Q[0]),
          'name':('',V[0],Q[1]),
          'trained':(P[u],V[v],Q[q]),
          'recombined':(P[cu],V[cv],Q[cq]),
          'prefix':(NEWP[j],V[v],Q[q]),
          'verb':(P[u],NEWV[j],Q[q]),
          'question':(P[u],V[v],NEWQ[j]),
          'joint':(NEWP[j],NEWV[(j+v)%4],NEWQ[(j+q)%4]),
          'synonym':(P[u],V[v],'The {} was '),
        }
        for k,temp in templates.items():
            for x,y in ((a,b),(b,a)):
                for r in (0,1):
                    p=render(x,y,extra,temp,r)
                    if k=='synonym':
                        p=p.rsplit('. ',1)[0]+'. The '+('former','latter')[r]+' was '
                    result.setdefault(k,[]).append((p,(x,y)[r]))
    return result


def surface(prompt,comma):
    fact,q=prompt.split('. ',1)
    if comma:fact=fact.split(', ')[-1]
    return fact.split()[2 if 'second' in q else 0]


@torch.no_grad()
def run(src,out,seed):
    dest=out/str(seed)
    m=cortex(src,seed,'cuda')
    weights=torch.load(dest/'heads.pt',map_location='cpu',weights_only=True)['heads']
    weights['single']=torch.load(out.parent/'bio056_01'/str(seed)/'heads.pt',map_location='cpu',weights_only=True)['heads'][2]
    heads={k:Reader(2).cuda().eval() for k in weights}
    for k,h in heads.items():h.load_state_dict(weights[k])
    raw={};summary={}
    for style,rows in suite().items():
        preds={k:[] for k in heads}
        for start in range(0,len(rows),384):
            data=encode(m,[p for p,t in rows[start:start+384]])
            for k,h in heads.items():preds[k]+=decode(m,h,data)
        for comma in [False,True]:
            preds['comma' if comma else 'fixed']=[dict(text=surface(p,comma)) for p,t in rows]
        raw[style]=dict(rows=rows,preds=preds)
        summary[style]={k:score(rows,pr) for k,pr in preds.items()}
    for name,obj in [('summary',summary),('raw',raw)]:
        (dest/(name+'.json')).write_text(json.dumps(obj))
    print(seed,[round(v['multi']['exact'],3) for v in summary.values()],flush=True)


def report(out):
    vals=[json.loads((out/str(s)/'summary.json').read_text()) for s in SEEDS]
    result={}
    for style,d in vals[0].items():
        result[style]={k:{metric:round(100*mean(v[style][k][metric] for v in vals),3) for metric in metrics}
                       for k,metrics in d.items()}
        print(style,*[round(result[style][k][metric],2) for k in ('single','noPrefix','multi','fixed','comma')
                      for metric in ('exact','quartet')])
    (out/'aggregate.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    for seed in map(int,sys.argv[3:]):run(src,out,seed)
    if len(sys.argv)==3:report(out)
