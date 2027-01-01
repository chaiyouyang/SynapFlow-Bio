"""Read both roles from exactly the same prefix given to the model. External diagnostics only."""
from cx054_tasks import *
from cx054_extra import extra

def diagnostic(m):
    # Fully crossed 8 x 8, independent roles; both sets of names change positions in the query.
    bank=NEW
    def sample(fills,ranking):
        prompts=[f'{x} met {y}{tail}. The {ranking} was ' for tail in fills for x in bank for y in bank]
        _,h=feed(m,prompts)
        return torch.cat(h,1).double(),prompts
    out={}
    for rank in ['first','second']:
        x,_=sample(['',' along a narrow path',' inside an empty room',' through the woods'],rank)
        z,ps=sample([' by a tall stone wall',' in the early morning',' in a peaceful place',' just before dinner'],rank)
        avg=x.mean(0)
        scale=(x-avg).square().sum(-1).mean().sqrt()
        x,z=(x-avg)/scale,(z-avg)/scale
        eye=torch.eye(8,device=DEVICE,dtype=x.dtype)
        labels=torch.cat((eye.repeat_interleave(8,dim=0),eye.repeat(8,1)),1).repeat(4,1)
        score=(z@x.T@torch.linalg.solve(x@x.T+.1*torch.eye(len(x),device=DEVICE),labels)).view(-1,2,8)
        correct=score.argmax(2)==labels.view(-1,2,8).argmax(2)
        preds=gen(m,ps,4)
        out[rank]=[dict(prompt=p,pred=d['text'],a=bank[(i//8)%8],b=bank[i%8],probe=v)
                   for i,(p,d,v) in enumerate(zip(ps,preds,correct.cpu().tolist()))]
    return out


@torch.no_grad()
def run(arm):
    common=extra()
    # Repeat the exact same template grid using only the training alphabet.
    vocab='abcdefghijklmnpqrstuvwxyz'
    r=random.Random(6547)
    mapping={}
    for v in common:
        a=v['target']
        if a not in mapping:mapping[a]=''.join(r.choices(vocab,k=3))
    for z in common:
        z['prompt']=re.sub(r'\b[a-z]{3}\b',lambda m:mapping.get(m[0],m[0]),z['prompt'])
        z['target']=mapping[z['target']]
    for s in t.SEEDS:
        model=load(arm,s,device=DEVICE)
        results=[]
        for j in range(0,len(common),512):
            rows=common[j:j+512]
            p=gen(model,[v['prompt'] for v in rows],4)
            results.extend([dict(**v,pred=w['text'],ok=w['text'][:3]==v['target']) for v,w in zip(rows,p)])
        put(f'common{arm}{s}',results)
        put(f'joint{arm}{s}',diagnostic(model))
        if arm=='D':put(f'jointR{s}',diagnostic(load(arm,s,0,DEVICE)))
        print(arm,s,flush=True)

if __name__=='__main__':run(sys.argv[3])
