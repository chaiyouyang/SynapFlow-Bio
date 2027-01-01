"""The R2 suite, identical prompts and four greedy steps. No answer input."""
import torch, sys, json
from pathlib import Path
from task_bio056_r3 import adapt, head_for, load, SEEDS, CODEC, base
from eval_bio056_r2 import suite, score, encode, decode
from statistics import mean


def trans_decode(m,head,ps,arm):
    lengths=torch.tensor(list(map(len,ps)),device=m.emb.weight.device)
    ids=torch.tensor([CODEC.encode_ids(p)+[0]*(max(map(len,ps))+4-len(p)) for p in ps],device=lengths.device)
    idx=torch.arange(len(ps),device=lengths.device)
    output=[]
    for t in range(4):
        a,b=m.hidden(ids[:,:-1])
        pos=lengths+t-1
        if arm=='shared':
            h=adapt(a,b)
            packed,_=head.memory(h,lengths)
            live=h[idx,pos]
            y=head.emit(head.plan(packed,live),live)
        elif arm=='native':
            y=head(b,pos[:,None])[:,0]
        else:
            y=m.out(b[idx,pos])
        x=y.argmax(-1)
        ids[idx,pos+1]=x
        output.append(x)
    return texts(output)


def texts(output):
    ans=[]
    for row in torch.stack(output,1).tolist():
        end=next((i for i,k in enumerate(row) if k<6),4)
        ans.append(dict(text=CODEC.decode_ids(row[:end])))
    return ans


@torch.no_grad()
def run(src,out,seed):
    d=out/str(seed)
    tr=load(src,out,seed,'shared')
    bio=load(src,out,seed,'bio')
    heads={}
    for arm in ('bio','shared','native'):
        h=head_for(seed,arm)
        h.load_state_dict(torch.load(d/(arm+'.pt'),weights_only=True,map_location='cpu'))
        heads[arm]=h.cuda().eval()
    training=[json.loads((d/(k+'.json')).read_text()) for k in heads]
    assert len({r['stream'] for r in training})==1
    old=json.loads((out.parent/'bio056_r2'/str(seed)/'raw.json').read_text())
    stats={};raw={}
    for style,rows in suite().items():
        assert [list(r) for r in rows]==old[style]['rows']
        preds={k:[] for k in (*heads,'bareT','bareBio')}
        for start in range(0,len(rows),384):
            ps=[p for p,t in rows[start:start+384]]
            data=encode(bio,ps)
            preds['bio']+=decode(bio,heads['bio'],data)
            from eval_bio055 import generate,feed
            preds['bareBio']+=generate(bio,None,feed(bio,ps))
            for k in ('shared','native','bareT'):
                preds[k]+=trans_decode(tr,heads.get(k),ps,k)
        stats[style]={k:score(rows,v) for k,v in preds.items()}
        stats[style]['old_diff']=sum(x['text']!=y['text'] for x,y in zip(preds['bio'],old[style]['preds']['multi']))
        raw[style]=dict(rows=rows,preds=preds)
    stats['bio_held']=base.validate(bio,base.corpus(CODEC,'heldout')[0].cuda())
    for k,v in [('summary',stats),('raw',raw)]:
        (d/(k+'.json')).write_text(json.dumps(v))
    print(seed,stats['trained'],flush=True)


def report(out):
    data=[json.loads((out/str(seed)/'summary.json').read_text()) for seed in SEEDS]
    summary={}
    for k in suite():
        summary[k]={a:{m:round(mean(s[k][a][m] for s in data)*100,3) for m in data[0][k][a]}
                    for a in ('bio','shared','native','bareBio','bareT')}
        print(k,*[round(a[m],2) for a in summary[k].values() for m in ('exact','quartet')])
    print('predictions changed',sum(s[k]['old_diff'] for s in data for k in summary))
    print('bio held',[s['bio_held'] for s in data])
    (out/'aggregate.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    for seed in SEEDS:run(src,out,seed)
    report(out)
