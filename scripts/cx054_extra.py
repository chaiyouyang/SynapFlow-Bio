from cx054_tasks import *
import itertools
rng=random.Random(98745)
pool=[''.join(z) for z in itertools.product('abcdefghijklmnopqrstuvwxyz',repeat=3)
      if 'o' in z and ''.join(z) not in texts['alice_train'].lower() and ''.join(z) not in NAMES]
rng.shuffle(pool)
def extra():
    data=[]
    for i in range(256):
        a,b=pool[2*i:2*i+2]
        for kind in ('single','double'):
            for template in ('match','query','fact','both'):
                for r in (0,1):
                    filler=['',' through the woods',' inside an empty room along a narrow path',' before the morning bell'][i%4]
                    fact=template in ('both','fact')
                    query=template in ('both','query')
                    w=[a,b][r]
                    if kind=='single':
                        first=f'Tag {w} was found' if not fact else f'Tag {w} was seen'
                        last=' The tag was ' if not query else ' Its tag was '
                    else:
                        first=f'{a} met {b}' if not fact else f'{a} saw {b}'
                        role=['first','second'][r]
                        last=f' The {role} was ' if not query else f' The {role} is '
                    p=first+filler+'.'+last
                    data.append(dict(id=i,kind=kind,style=template,role=r,prompt=p,target=w,within=len(p)+4<=81))
    return data

@torch.no_grad()
def test(arm):
    rows=extra()
    for s in t.SEEDS:
        m=load(arm,s,device=DEVICE)
        values=[]
        for j in range(0,len(rows),512):
            b=rows[j:j+512]
            pr=gen(m,[r['prompt'] for r in b],4)
            values.extend([dict(pred=v['text'],ok=v['text'][:3]==r['target'],**r) for r,v in zip(b,pr)])
        put(f'extra{arm}{s}',values)
        keys={};pred={}
        for i in range(4):
            names=pool[i*8:i*8+8]
            keys[str(i)],_=memory(m,names)
        put(f'hidden{arm}{s}',keys)
        synth=[r['prompt']+r['target']+'.' for r in rows if r['style']=='match']
        put(f'synth{arm}{s}',stats(*lm(m.cpu(),synth,80)))
        print(arm,s,flush=True)
if __name__=='__main__':test(sys.argv[3])
