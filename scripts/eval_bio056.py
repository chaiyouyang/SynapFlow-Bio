"""Greedy 0.5.6 answer-only evaluation and detached probes."""
from bio056 import Reader, CODEC, cortex, features, SEEDS
from eval_bio055 import cases, score
from probe_bio055 import sample
from trace_bio055 import fit
from pathlib import Path
import torch,json,sys


def encode(m,prompts):
    width=max(map(len,prompts))
    ids=torch.tensor([CODEC.encode_ids(p)+[0]*(width-len(p)) for p in prompts],device=m.emb.weight.device)
    lengths=torch.tensor(list(map(len,prompts)),device=ids.device)
    _,h=features(m,ids)
    return h,lengths,h[torch.arange(len(h),device=h.device),lengths-1]


def decode(m,head,data,control='normal',return_state=False):
    h,n,cue=data
    packed,w=head.memory(h,n,control)
    start=head.plan(packed,cue)
    independent=(head.stage==4) != (control=='toggle')
    live=cue
    d=torch.zeros_like(cue)
    tokens=[];plans=[]
    for t in range(4):
        lock=(head.stage>=3) != (control=='unlock')
        plan=start if lock else head.plan(packed,live)
        if control=='swap':plan=plan.reshape(-1,2,192).flip(1).reshape(-1,192)
        plans.append(plan)
        x=head.emit(plan,d if independent else live).argmax(1)
        tokens.append(x)
        if independent:
            d=torch.cat(m.step(x,list(d.chunk(2,1)))[1],1)
        if not independent or not lock:
            live=torch.cat(m.step(x,list(live.chunk(2,1)))[1],1)
    pred=[]
    for ids in torch.stack(tokens,1).tolist():
        end=next((i for i,k in enumerate(ids) if k<6),4)
        pred.append(dict(text=CODEC.decode_ids(ids[:end])))
    if return_state:return packed,plans[0],plans[2]
    return pred


def probes(m,heads,rows):
    train=sample()
    states=[[] for _ in heads]
    for r in (train,rows):
        for i in range(0,len(r),512):
            data=encode(m,[p for p,_ in r[i:i+512]])
            for j,h in enumerate(heads):
                states[j].append(torch.stack(decode(m,h,data,return_state=True),1))
    targets=torch.tensor([[ord(c)-97 for c in t] for p,t in train+rows],device='cuda')
    results={}
    for j,parts in enumerate(states):
        allx=torch.cat(parts)
        results[j]={}
        for role in range(2):
            z=allx[role::2]
            t=targets[role::2]
            k=len(train)//2
            results[j][role]=[fit(z[:k,i],z[k:,i],t[:k],t[k:]).tolist() for i in range(3)]
    return results


@torch.no_grad()
def run(src,out,seed):
    m=cortex(src,seed,'cuda')
    dest=out/str(seed)
    ck=torch.load(dest/'heads.pt',weights_only=True,map_location='cpu')
    heads=[Reader(i).cuda().eval() for i in range(5)]
    for h,state in zip(heads,ck['heads']):h.load_state_dict(state)
    summary={};raw={}
    for style in ['same','fact','query','balanced','lead','long']:
        rows=cases(style)
        if style=='lead':rows=[('Today, '+p,t) for p,t in rows]
        if style=='long':rows=[(p.replace('. The',' during a very cold and snowy winter afternoon. The'),t) for p,t in rows]
        data=encode(m,[p for p,_ in rows])
        summary[style]={};raw[style]={'rows':rows,'preds':{}}
        for j,h in enumerate(heads):
            controls=['normal']
            if style=='same':
                controls+=['erase','uniform','decay']
                if j>=3:controls+=['unlock','toggle','swap']
            for c in controls:
                tag=str(j) if c=='normal' else str(j)+'_'+c
                preds=decode(m,h,data,c)
                raw[style]['preds'][tag]=preds
                summary[style][tag]=score(rows,preds)
    summary['probe']=probes(m,heads,cases('same'))
    for name,obj in [('raw',raw),('summary',summary)]:
        (dest/(name+'.json')).write_text(json.dumps(obj))
    print(seed,[summary['same'][str(j)]['exact'] for j in range(5)],flush=True)


if __name__=='__main__':
    for s in map(int,sys.argv[3:]):run(Path(sys.argv[1]),Path(sys.argv[2]),s)
