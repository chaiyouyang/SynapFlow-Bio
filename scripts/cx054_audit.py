"""Independent frozen 0.5.4 evaluation. Inputs: training output root and separate result root."""
import torch, json, sys, math, hashlib, numpy as np
from pathlib import Path
import bio054_train as t
from torch.nn import functional as F

torch.set_num_threads(1)
ROOT,DEST=map(Path,sys.argv[1:3])
C=t.EnglishCharCodec047()
def put(key,data):
    (DEST/(key+'.json')).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
def read(name):
    return ' '.join((t.CORPUS/(name+'.txt')).read_text().split())
texts={k:read(k) for k in ['alice_train','alice_val','alice_heldout','sherlock_ch1','sherlock_ch2']}
def load(a,s,n=10000000,device='cpu'):
    torch.manual_seed(s)
    m=t.Selective()
    if n:
        pt=torch.load(ROOT/a/str(s)/(str(n)+'.pt'),map_location='cpu',weights_only=True)
        assert pt['step']*4000==n and pt['meta']['seed']==s and pt['meta']['arm']==a
        for k in ('train','val'):
            assert pt['meta'][k+'_sha']==hashlib.sha256(texts['alice_'+k].encode()).hexdigest()
        m.load_state_dict(pt['model'])
    assert sum(p.numel() for p in m.parameters())==1004037
    return m.to(device).eval().requires_grad_(False)


def stats(scores,targets):
    valid=targets>=0
    logits=scores[valid]
    y=targets[valid]
    top=logits.topk(5).indices
    return dict(n=len(y),bpc=float(F.cross_entropy(logits.double(),y)/math.log(2)),
                top1=float(top[:,0].eq(y).float().mean()),top5=float((top==y[:,None]).any(1).float().mean()))


def lm(m,strings,span=None):
    inputs=[];targets=[]
    for text in strings:
        ids=C.encode_ids(text)
        assert C.unk_id not in ids
        width=span or len(ids)
        for p in range(0,len(ids)-1,width):
            inputs.append(torch.tensor(ids[p:p+width][:len(ids)-1-p]))
            targets.append(torch.tensor(ids[p+1:p+1+width]))
    x=torch.nn.utils.rnn.pad_sequence(inputs,padding_value=C.pad_id)
    y=torch.nn.utils.rnn.pad_sequence(targets,padding_value=-100)
    h=None
    scores=[]
    for i in range(len(x)):
        logits,h=m.step(x[i],h)
        scores.append(logits)
    return torch.stack(scores),y


def audit():
    evidence={}
    torch.manual_seed(154)
    for depth in [1,2]:
        m=t.Selective(24,32,10,depth).double()
        x=torch.randint(6,101,(25,4))
        t.gradients(m,x,'D')
        gd={k:p.grad.clone() for k,p in m.named_parameters()}
        t.gradients(m,x,'E')
        errs={k:float((p.grad-gd[k]).abs().max()) for k,p in m.named_parameters()}
        assert max(v for k,v in errs.items() if k.startswith(f'blocks.{depth-1}.gate.') or k.startswith(f'blocks.{depth-1}.value.'))<1e-10
        evidence['grad'+str(depth)]=errs
    for k,text in texts.items():
        if k=='alice_train':continue
        train=texts['alice_train']
        evidence[k]={}
        for n in [32,80]:
            keys={train[i:i+n] for i in range(len(train)-n+1)}
            evidence[k][str(n)]=sum(text[i:i+n] in keys for i in range(len(text)-n+1))
    for a in 'DE':
        logs={}
        for row in map(json.loads,(ROOT/(a+'.log')).read_text().splitlines()):
            if 'params' in row: s=row['seed']; logs[s]={}
            if 'first_batch_sha' in row:
                x=next(t.stream(C,t.corpus(C,'train')[0],s))
                assert row['first_batch_sha']==hashlib.sha256(x.numpy().tobytes()).hexdigest()
            if 'val_bpc_80' in row:
                logs[s][row['characters']]=row['val_bpc_80']
        for s in t.SEEDS:
            for n,reported in logs[s].items():
                m=load(a,s,n)
                got=stats(*lm(m,[texts['alice_val']],80))
                assert abs(got['bpc']-reported)<1e-5
                evidence[f'{a}{s}_{n}']=dict(**got,logged=reported)
    put('audit',evidence)
    print('audit ok',max(abs(v['logged']-v['bpc']) for v in evidence.values() if 'logged' in v),flush=True)


def language(a,s):
    m=load(a,s)
    result={k:stats(*lm(m,[v],80)) for k,v in texts.items() if k!='alice_train'}
    names=list(result)
    logits,y=lm(m,[texts[k] for k in names])
    for i,k in enumerate(names):
        result[k+'_continuous']=stats(logits[:,i],y[:,i])
    put(f'language{a}{s}',result)
    print(a,s,result['alice_heldout']['bpc'],flush=True)


if __name__=='__main__':
    if len(sys.argv)==3:audit()
    else:language(sys.argv[3],int(sys.argv[4]))
