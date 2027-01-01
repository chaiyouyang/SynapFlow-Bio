"""Answer-blind greedy test except for explicitly identified oracle routing."""
import torch, sys, json, math
from pathlib import Path
from bio055 import CODEC, SEEDS, cortex, features, base
from bio055_routes import MODES, Routes
from eval_bio055 import feed, cases, score, dialogue, generate


def decode(m,head,state,control='normal'):
    y,h=state
    gen=torch.Generator(device=y.device).manual_seed(12755)
    outputs=[]; gates=[]
    for t in range(4):
        z=torch.cat(h,1)
        if head.mode in ('oracle','random'):
            route=(torch.arange(len(z),device=z.device)%2).float() if head.mode=='oracle' else torch.randint(
                    2,(len(z),),device=z.device,generator=gen).float()
            if t==3:route.fill_(.5)
            delta=head(z,route)
        else:
            delta,g=head(z,details=True)
            if g is not None:
                r=g.sigmoid()
                gates.append(r)
                if control=='flip':delta=head(z,1-r)
                if control=='mix':delta=head(z,torch.full_like(r,.5))
        x=(y+delta).argmax(-1)
        outputs.append(x)
        y,h=m.step(x,h)
    preds=[]
    for ids in torch.stack(outputs,1).tolist():
        end=next((i for i,k in enumerate(ids) if k<6),4)
        preds.append(dict(text=CODEC.decode_ids(ids[:end])))
    return preds,torch.stack(gates,1).cpu() if gates else None


@torch.no_grad()
def run(src,out,seed):
    dest=out/str(seed)
    m=cortex(src,seed,'cuda')
    ck=torch.load(dest/'routes.pt',weights_only=True)
    heads={k:Routes(k).cuda() for k in MODES}
    for k,v in heads.items():v.load_state_dict(ck['heads'][k])
    details={}; summary={}
    for style in ('same','query','fact','balanced'):
        rows=cases(style)
        state=feed(m,[p for p,t in rows])
        summary[style]={}
        details[style]=dict(rows=rows,preds={},gates={})
        for k,v in heads.items():
            for ctrl in (['normal','flip','mix'] if style=='same' and k in ('auto','aux') else ['normal']):
                tag=k if ctrl=='normal' else k+'_'+ctrl
                preds,g=decode(m,v,state,ctrl)
                details[style]['preds'][tag]=preds
                stats=score(rows,preds)
                if g is not None and ctrl=='normal':
                    details[style]['gates'][k]=g.tolist()
                    stats['role_acc']=((g>=.5)==(torch.arange(len(rows))[:,None]%2)).float().mean(0).tolist()
                    stats['gate_means']=[g[j::2].mean(0).tolist() for j in range(2)]
                if k in ('auto','aux','shared') and ctrl=='normal':
                    assert [p['text'] for p in preds]==[p['text'] for p in generate(m,v,state)]
                summary[style][tag]=stats
    details['chat']={};summary['transfer']={}
    xy,sha=base.corpus(CODEC,'heldout')
    xs=torch.nn.functional.pad(xy[:-1],(0,-(len(xy)-1)%80),value=-1).view(-1,80).cuda()
    y,h=features(m,xs)
    for k in ('shared','auto','aux'):
        logits=y+heads[k](h)
        bpc=torch.nn.functional.cross_entropy(logits.flatten(0,1)[:len(xy)-1],xy[1:].cuda()).item()/math.log(2)
        d=dialogue(m,heads[k])
        details['chat'][k]=d
        summary['transfer'][k]=dict(bpc=bpc,single=sum(r['strict'] for r in d['single']),
            content=sum(r['content'] for r in d['single']),two=sum(all(r['strict'] for r in group) for group in d['two']))
    for name,obj in [('summary',summary),('raw',details)]:
        (dest/(name+'.json')).write_text(json.dumps(obj))
    print(seed,summary['same']['auto'],flush=True)


if __name__=='__main__':
    for seed in SEEDS:run(Path(sys.argv[1]),Path(sys.argv[2]),seed)
