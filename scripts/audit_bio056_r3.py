"""Estimate training matrix FLOPs. Excludes elementwise traces, norm, embeddings, softmax, optimizer and validation."""
import sys,json,hashlib
from pathlib import Path
from statistics import mean
from bio056_r3 import base,CODEC,SEEDS

# Linear projection MACs per token. Each training MAC counts as 2 FLOPs x 3 for fwd + gradients.
bio=2*(3*256*512+3*256*104)+256*101
tr=2*(4*256**2+2*256*412)
native=256*128+4*128**2+2*128*365+128*101

def audit(src,out):
    log=[json.loads(l) for l in (out/'D.log').read_text().splitlines() if l.startswith('{')]
    old=[r for r in log if r.get('step')==2500]
    assert len(old)==3
    results={}
    book,_=base.corpus(CODEC,'train')
    for idx,seed in enumerate(SEEDS):
        d=out/str(seed)
        info={k:json.loads((d/(k+'.json')).read_text()) for k in ['bio','base','native','shared']}
        batches=base.stream(CODEC,book,seed)
        sha=hashlib.sha256()
        for _ in range(2500):sha.update(next(batches).numpy().tobytes())
        assert sha.hexdigest()==info['base']['stream']
        r=info['bio']
        n,sq=r['padded'],r['sq']
        # Full square attention equivalent at padded lengths (causal kernels can do less).
        head=6*(n*(8+48)*256+48000*(384*192+8*48)+192000*(2*256*192+192*101))
        backbone=2*(n*tr+2*2*256*sq)
        info['D']=old[idx]
        info['TFLOPs']=dict(D=6*bio*1e7/1e12,T=6*(tr+256*101+2*2*80*256)*1e7/1e12,
          bio=(2*bio*(n+144000)+head)/1e12,shared=(backbone+head)/1e12,
          native=(backbone+6*(n*native+2*128*sq))/1e12)
        results[seed]=info
    (out/'resources.json').write_text(json.dumps(results,indent=2))
    for stage,metric in [('TFLOPs',k) for k in ('D','T','bio','shared','native')]+[(k,'seconds') for k in ('base','bio','shared','native')]:
        print(stage,metric,mean(r[stage][metric] for r in results.values()))

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
