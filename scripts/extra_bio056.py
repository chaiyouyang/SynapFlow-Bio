"""Post-hoc fourth cell of decay x write. Verify streaming on all arms."""
from bio056 import Reader, cortex, train, norm
from eval_bio056 import encode,decode,cases,score
import torch,json,sys
from pathlib import Path

@torch.no_grad()
def verify(src,out,seed):
    d=out/str(seed)
    m=cortex(src,seed,'cuda')
    results={}
    for style in ('same','fact','query'):
        rows=cases(style)
        h,n,c=encode(m,[p for p,t in rows])
        models=[Reader(i) for i in range(5)]+[Reader(2,True)]
        ck=[torch.load(d/name,weights_only=True)['heads'] for name in ('heads.pt','extra.pt')]
        for j,(head,state) in enumerate(zip(models,ck[0]+ck[1])):
            head.load_state_dict(state)
            head.cuda()
            if style=='same':
                # Online accumulators without storing previous tokens in the reader.
                s=h.new_zeros(len(h),8,48)
                mass=h.new_zeros(len(h),8,1)
                for t in range(h.size(1)):
                    z=norm(h[:,t])
                    gate=(2*head.write(z)).sigmoid().unsqueeze(-1)
                    decay=.7788007830714049 if j in (0,5) else 1.
                    active=(t<n)[:,None,None]
                    s=torch.where(active,s*decay+gate*head.value(z)[:,None],s)
                    mass=torch.where(active,mass*decay+gate,mass)
                packed=head.pack((s/mass).flatten(1))
                expected=head.memory(h,n)[0]
                torch.testing.assert_close(expected,packed,rtol=1e-4,atol=2e-5)
                results['stream_error_'+str(j)]=(expected-packed).abs().max().item()
            if j==5:
                preds=decode(m,head,(h,n,c))
                results[style]=score(rows,preds)
                results[style+'_preds']=preds
    (d/'extra.json').write_text(json.dumps(results))
    print(seed,results['same'],flush=True)

if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    for seed in map(int,sys.argv[3:]):
        if not (out/str(seed)/'extra.pt').exists():train(src,out,seed,True)
        verify(src,out,seed)
