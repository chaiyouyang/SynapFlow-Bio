from cx054_audit import *
import random,re,time
from collections import Counter
from bio052_delay import LEAD,PREFIX,TAIL,CONDITIONS,NAMES
from bio054_probe import TRAIN_P,TRAIN_S

DEVICE='cuda'
GAPS=[0,1,2,4,8,16,32,64,128]
NEW=['qev','zif','bny','hux','jag','puc','vek','waz']
# extension with no repeated training fillers
TAILS=[TAIL[0]+' Each day they waited quietly until sunset. No one had passed that way since the river rose last spring.',
       TAIL[1]+' Later a carriage pulled up at the gate. The driver climbed down and went inside to return a parcel.']
TRAILS=[s+' Before long everyone had gone home to bed. That evening the weather changed and the little town fell silent.' for s in TRAIN_S]


def feed(m,prompts,clear=False):
    ids=[C.encode_ids(p) for p in prompts]
    width=max(map(len,ids))
    tokens=torch.tensor([[-1]*(width-len(r))+r for r in ids],device=DEVICE).T
    h=None
    for token in tokens:
        y,h=m.step(token.clamp_min(0),h)
        h=[a*(token>=0)[:,None] for a in h]
    return y,h


def extract(m,prefixes,tails,names,clear=False):
    ps=[(p+n,t) for p in prefixes for t in tails for n in names]
    _,h=feed(m,[p for p,_ in ps])
    if clear:h=[v*0 for v in h]
    tok=torch.tensor([C.encode_ids(t[:128]) for _,t in ps],device=DEVICE).T
    assert len(tok)==128
    states=[torch.cat(h,1)]
    for i,tok_i in enumerate(tok,1):
        _,h=m.step(tok_i,h)
        if i in GAPS:states.append(torch.cat(h,1))
    return torch.stack(states).double()


def match(x,y):
    # batch = gap, balanced train and held templates
    avg=x.mean(1,keepdim=True)
    scale=(x-avg).square().sum(-1).mean(1)[:,None,None].sqrt().clamp_min(1e-12)
    x,y=(x-avg)/scale,(y-avg)/scale
    n=x.size(1)
    labels=torch.eye(8,dtype=x.dtype,device=DEVICE).repeat(n//8,1)
    perm=np.random.default_rng(547).permutation(n)
    targets=torch.cat([labels,labels[perm]],1)
    w=torch.linalg.solve(x@x.mT+.1*torch.eye(n,device=DEVICE),targets.expand(len(x),-1,-1))
    pred=(y@x.mT@w).reshape(len(x),-1,2,8)
    won=pred==pred.amax(-1,keepdim=True)
    acc=(won/won.sum(-1,keepdim=True)).reshape(len(x),-1,8,2,8).diagonal(dim1=2,dim2=4).mean((1,3))
    return acc.cpu().tolist(),pred.cpu().float().numpy()


def memory(m,names,zero=False):
    x=extract(m,TRAIN_P,TRAILS,names,zero)
    y=extract(m,[l+p for l in LEAD for p in PREFIX],TAILS,names,zero)
    slist=[slice(None,512),slice(512,None),slice(None)]
    results={}; raw={}
    for key,sl in zip(('lower','upper','both'),slist):
        a,b=x[:,:,sl],y[:,:,sl]
        scores,raw[key]=match(a,b)
        z=F.normalize(b,dim=-1).view(len(GAPS),8,8,-1)
        sim=z@z.flip(1).mT
        within=z@z.mT
        idx=sim.diagonal(dim1=-2,dim2=-1).mean((1,2))-within[:,:,~torch.eye(8,dtype=torch.bool,device=DEVICE)].mean((1,2))
        ties=sim==sim.amax(-1,keepdim=True)
        winners=ties/ties.sum(-1,keepdim=True)
        acc=winners.diagonal(dim1=-2,dim2=-1).mean((1,2))
        results[key]=dict(ridge=[v[0] for v in scores],shuffle=[v[1] for v in scores],cos=acc.tolist(),index=idx.tolist())
    return results,raw


def scenes():
    rng=random.Random(90415)
    rows=[]
    fills=['',' along a narrow path',' by a tall stone wall inside an empty room',
           ' by a tall stone wall inside an empty room through the woods before the dusk fell']
    def word():return ''.join(rng.choices('abcdefghijklmnpqrstuvwxyz',k=3))
    for i in range(256):
        x,y=word(),word()
        while x[0]==y[0] or x in NAMES or y in NAMES:x,y=word(),word()
        ext=fills[i%4]
        for swap,(a,b) in enumerate([(x,y),(y,x)]):
            for style in ['seen','paraphrase']:
                start=f'{a} met {b}{ext}.' if style=='seen' else f'{a} greeted {b}{ext}.'
                for r in [0,1]:
                    rank=['first','second'][r]
                    tail=f' The {rank} was ' if style=='seen' else f' The {rank} name was '
                    rows.append(dict(group=i,style=style,role=r,swap=swap,prompt=start+tail,
                        target=[a,b][r],other=[b,a][r],gap=len(ext),first=a,last=b))
    return rows


def gen(m,prompts,limit,temp=0,seed=903,clear=False):
    rng=torch.Generator(device=DEVICE).manual_seed(seed)
    y,h=feed(m,prompts)
    if clear:y,h=feed(m,[p[-10:] for p in prompts])
    out=[]
    for i in range(limit):
        k=y.argmax(-1) if not temp else torch.multinomial((y/temp).softmax(-1),1,generator=rng).flatten()
        out.append(k)
        y,h=m.step(k,h)
    results=[]
    for ids in torch.stack(out,1).tolist():
        stop='cap'
        for j,k in enumerate(ids):
            if k<6:
                stop='eos' if k==C.eos_id else 'special'
                ids=ids[:j]; break
        results.append(dict(text=C.decode_ids(ids),stop=stop))
    return results


def recall(m):
    rows=scenes()
    for j in range(0,len(rows),512):
        batch=rows[j:j+512]
        prompts=[r['prompt'] for r in batch]
        preds=gen(m,prompts,4)
        cut=gen(m,prompts,4,clear=True)
        for r,p,c in zip(batch,preds,cut):
            z=p['text']; t=r['target']
            r.update(pred=z,first_ok=z[:1]==t[:1],exact=z[:3]==t,period=z==t+'.',
                     last10=c['text'][:3]==t,copy_last=r['last']==t,copy_first=r['first']==t)
    return rows


def dialogue(m):
    from eval_bio053 import load_cases,prompt,correct
    pairs=[json.loads(s) for s in Path('eval/english_two_turn_v1.jsonl').read_text().splitlines()]
    cases=load_cases()
    r1=gen(m,[prompt(x['turns']) for x in cases]+[prompt(x['first']) for x in pairs],24)
    second=gen(m,[prompt(x['first'])+' '+a['text']+' '+prompt(x['second']) for x,a in zip(pairs,r1[len(cases):])],24)
    def judge(record,target):
        txt=record['text'].strip().lower()
        first=re.split('[.!?]',txt)[0].strip()
        allowed={target.lower()}
        if target=='unknown':allowed|={"i don't know","i do not know"}
        return {**record,'strict':correct(record,target),'content':first in allowed,
                'mention':any(re.search(r'\b'+re.escape(t)+r'\b',txt) for t in allowed)}
    return dict(single=[dict(id=q['id'],**judge(a,q['answer'])) for q,a in zip(cases,r1)],
                two=[dict(id=q['id'],first=judge(a,q['answers'][0]),second=judge(b,q['answers'][1]))
                     for q,a,b in zip(pairs,r1[len(cases):],second)])


def generate(m):
    ps=['Once upon a time','The little girl','Alice was','My name is','I have a dog','The cat is',
        'What is your name?','I think','One morning','He looked','She said','The sun','In a house',
        'There was','It was','On the table','A young boy','At last','Why did','The door']
    vocab=set(re.findall('[a-z]+',texts['alice_train'].lower()))
    src=texts['alice_train']
    allrows=[]
    for temp in [0,.7,1.]:
        torch.cuda.synchronize()
        begin=time.perf_counter()
        out=gen(m,ps,128,temp)
        torch.cuda.synchronize()
        sec=time.perf_counter()-begin
        for p,r in zip(ps,out):
            t=r['text']
            words=re.findall('[a-z]+',t.lower())
            grams=[t[i:i+4] for i in range(len(t)-3)]
            longest=0
            for i in range(len(t)):
                while i+longest<len(t) and t[i:i+longest+1] in src:longest+=1
            allrows.append(dict(**r,prompt=p,temp=temp,lex=sum(w in vocab for w in words)/max(1,len(words)),
                          rep4=1-len(set(grams))/max(1,len(grams)),longest=longest,seconds20=sec))
    return allrows


@torch.no_grad()
def main(arm):
    for s in t.SEEDS:
        for n in [0,100000,1000000,10000000]:
            if not n and arm=='E':continue
            m=load(arm,s,n,DEVICE)
            label=f'{arm}{s}_{n}'
            results={};arrays={}
            for k,names in [('original',NAMES),('fresh',NEW)]:
                results[k],vals=memory(m,names)
                arrays.update({k+'_'+j:v for j,v in vals.items()})
            if n==10000000:
                results['clear'],_=memory(m,NEW,True)
                put('recall'+label,recall(m))
                put('dialogue'+label,dialogue(m))
                put('gen'+label,generate(m))
            put('memory'+label,results)
            np.savez_compressed(DEST/('pred'+label+'.npz'),**arrays)
            print(label,np.round(results['fresh']['both']['ridge'],3),flush=True)


if __name__=='__main__':main(sys.argv[3])
