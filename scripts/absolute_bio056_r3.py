"""Post-hoc position sensitivity. Rerun at fixed budget, no selection of checkpoints."""
from bio056_r3 import train as pretrain, SEEDS
from task_bio056_r3 import train,load,head_for
from eval_bio056_r3 import suite,trans_decode,score
from pathlib import Path
from statistics import mean
import torch,sys,json

@torch.no_grad()
def evaluate(src,out,seed):
    d=out/str(seed)
    m=load(src,out,seed,'absolute')
    h=head_for(seed,'absolute').cuda()
    h.load_state_dict(torch.load(d/'absolute.pt',weights_only=True))
    summary={};raw={}
    for style,rows in suite().items():
        preds=[]
        for i in range(0,len(rows),384):
            preds+=trans_decode(m,h,[p for p,t in rows[i:i+384]],'shared')
        summary[style]=score(rows,preds)
        raw[style]=preds
    (d/'raw.json').write_text(json.dumps(raw))
    (d/'summary.json').write_text(json.dumps(summary))
    return summary


if __name__=='__main__':
    src,root=map(Path,sys.argv[1:3])
    out=root/'absolute'
    results=[]
    for seed in SEEDS:
        pretrain(src,out,seed,True)
        train(src,out,seed,'absolute')
        for a,b in [('base','base'),('absolute','shared')]:
            assert json.loads((out/str(seed)/(a+'.json')).read_text())['stream']==json.loads((root/str(seed)/(b+'.json')).read_text())['stream']
        results.append(evaluate(src,out,seed))
    pooled={k:{m:100*mean(r[k][m] for r in results) for m in results[0][k]} for k in results[0]}
    (out/'aggregate.json').write_text(json.dumps(pooled,indent=2))
    print({k:v['exact'] for k,v in pooled.items()})
