"""Frozen greedy paired evaluation. Never feeds a reference continuation."""
import json, math, random, sys, re
from pathlib import Path
import torch
import torch.nn.functional as F
from bio055 import CODEC, ARMS, Head, SEEDS, FILL, base, pair, quartet, cortex, features
from eval_bio053 import load_cases, prompt, correct


def cases(style):
    rng=random.Random(55001)
    rows=[]
    for i in range(256):
        a,b=pair(rng,True)
        extra=rng.choice(FILL)
        if i%3==0:extra+=rng.choice(FILL[1:])
        rows.extend(quartet(a,b,extra,style))
    return rows


def feed(m,ps):
    ids=[CODEC.encode_ids(p) for p in ps]
    width=max(map(len,ids))
    xs=torch.tensor([[-1]*(width-len(t))+t for t in ids],device=m.emb.weight.device)
    h=None
    for x in xs.T:
        y,h=m.step(x.clamp_min(0),h)
        h=[v*(x>=0)[:,None] for v in h]
    return y,h


def generate(m,head,state,n=4,control='normal'):
    y,h=state
    tokens=[]
    for t in range(n):
        logits=y if head is None else y+head(torch.cat(h,1),control if t==0 else 'normal')
        x=logits.argmax(-1)
        tokens.append(x)
        y,h=m.step(x,h)
    out=[]
    for row in torch.stack(tokens,1).tolist():
        stop='cap'
        for i,x in enumerate(row):
            if x<6:
                stop='eos' if x==CODEC.eos_id else 'special'
                row=row[:i]
                break
        out.append(dict(text=CODEC.decode_ids(row),stop=stop))
    return out


def score(rows,preds):
    texts=[p['text'] for p in preds]
    ok=[p[:3]==t for (_,t),p in zip(rows,texts)]
    def avg(x):return sum(x)/len(x)
    return dict(first=avg(ok[::2]),second=avg(ok[1::2]),exact=avg(ok),
                quartet=avg([all(ok[i:i+4]) for i in range(0,len(rows),4)]),
                both=avg([all(ok[i:i+2]) for i in range(0,len(rows),2)]),
                period=avg([p==t+'.' for (_,t),p in zip(rows,texts)]),
                wrong_role=avg([p[:3]==rows[i^1][1] for i,p in enumerate(texts)]))


def dialogue(m,head):
    singles=load_cases()
    pairs=[json.loads(s) for s in Path('eval/english_two_turn_v1.jsonl').read_text().splitlines()]
    def run(ps):return generate(m,head,feed(m,ps),24)
    a=run([prompt(q['turns']) for q in singles])
    b=run([prompt(q['first']) for q in pairs])
    c=run([prompt(q['first'])+' '+r['text']+' '+prompt(q['second']) for q,r in zip(pairs,b)])
    def judge(row,t):
        allowed={t.lower()}
        if t=='unknown':allowed.update(["i don't know","i do not know"])
        return dict(**row,strict=correct(row,t),content=re.split('[.!?]',row['text'].lower())[0].strip() in allowed)
    return dict(single=[judge(r,q['answer']) for r,q in zip(a,singles)],
                two=[[judge(x,q['answers'][0]),judge(y,q['answers'][1])] for x,y,q in zip(b,c,pairs)])


@torch.no_grad()
def evaluate(src,root,seed):
    m=cortex(src,seed,'cuda')
    ck=torch.load(root/str(seed)/'heads1000.pt',weights_only=True,map_location='cpu')
    heads={'base':None}
    for key,(cond,_) in ARMS.items():
        model=Head(cond)
        model.load_state_dict(ck['heads'][key])
        heads[key]=model.eval().cuda()
    details={}; summary={}
    for style in ('same','fact','query','balanced'):
        rows=cases(style)
        state=feed(m,[p for p,_ in rows])
        results={}
        for key,head in heads.items():
            for ctrl in (['normal','zero','swap'] if head and style=='same' else ['normal']):
                tag=key if ctrl=='normal' else key+'_'+ctrl
                results[tag]=generate(m,head,state,control=ctrl)
        details[style]=dict(rows=rows,preds=results)
        summary[style]={k:score(rows,v) for k,v in results.items()}
    xy,sha=base.corpus(CODEC,'heldout')
    # All transitions once, reset state every 80 predictions.
    xs=F.pad(xy[:-1],(0,-((len(xy)-1))%80),value=-1).view(-1,80).cuda()
    y,h=features(m,xs)
    details['book_sha']=sha
    details['chat']={};summary['transfer']={}
    for key,head in heads.items():
        logits=y if head is None else y+head(h)
        bpc=F.cross_entropy(logits.flatten(0,1)[:len(xy)-1],xy[1:].cuda()).item()/math.log(2)
        d=dialogue(m,head)
        details['chat'][key]=d
        summary['transfer'][key]=dict(bpc=bpc,single=sum(r['strict'] for r in d['single']),
            content=sum(r['content'] for r in d['single']),two=sum(all(r['strict'] for r in group) for group in d['two']))
    for name,obj in [('summary',summary),('raw',details)]:
        (root/str(seed)/(name+'.json')).write_text(json.dumps(obj))
    print(seed,summary['same']['D'],summary['transfer']['D'])


if __name__=='__main__':
    for seed in SEEDS:evaluate(Path(sys.argv[1]),Path(sys.argv[2]),seed)
