"""Post-hoc paired tests on new draws. Surface baseline never used by the network."""
from bio056 import Reader, SEEDS, cortex
from bio055 import pair, quartet, FILL
from eval_bio056 import encode,decode,score
from pathlib import Path
import torch,sys,random,json


def suite():
    rng=random.Random(560091)
    rows=[]
    for i in range(256):
        a,b=pair(rng,True)
        rows.extend(quartet(a,b,rng.choice(FILL)))
    yield 'fresh',rows
    yield 'verb3',[(p.replace(' met ',' saw ',1),t) for p,t in rows]
    yield 'role',[(p.replace('The first was','The former was').replace('The second was','The latter was'),t) for p,t in rows]
    yield 'question',[(p.split('. The ')[0]+'. Who was mentioned '+p.split('. The ')[1].split()[0]+'? ',t) for p,t in rows]
    yield 'prefix', [('At noon, '+p,t) for p,t in rows]


@torch.no_grad()
def run(src,out,seed):
    m=cortex(src,seed,'cuda')
    d=out/str(seed)
    state=torch.load(d/'heads.pt',weights_only=True)['heads'][2]
    h=Reader(2).cuda()
    h.load_state_dict(state)
    results={}
    for name,rows in suite():
        data=encode(m,[p for p,t in rows])
        preds=decode(m,h,data)
        # Fixed word-index heuristic. No interpretation of unseen synonyms.
        copy=[dict(text=p.split()[2 if 'second' in p.split('.')[1] else 0]) for p,t in rows]
        results[name]=dict(model=score(rows,preds),copy=score(rows,copy),preds=preds,rows=rows)
    (d/'transfer.json').write_text(json.dumps(results))
    print(seed,[v['model']['exact'] for v in results.values()])

if __name__=='__main__':
    for seed in SEEDS:run(Path(sys.argv[1]),Path(sys.argv[2]),seed)
