"""Seven-arm matched screening on frozen Bio052 checkpoints."""
from bio053_core import ARMS,Cortex
from bio052_delay import GAPS,NAMES,LEAD,PREFIX,TAIL,CONDITIONS,compare
from pathlib import Path
import torch
import numpy as np
import sys,json,time


@torch.no_grad()
def delay(model,arm,control='intact'):
    prompts = [LEAD[p]+PREFIX[t]+n for p,t,s in CONDITIONS for n in NAMES]
    tails = torch.tensor([model.codec.encode_ids(TAIL[s][:32]) for p,t,s in CONDITIONS
                          for _ in NAMES],device=model.device).T
    count,_ = model.feed(prompts,arm)
    out = [count[model.c.sl_ctx].T/12]
    if control=='clear':
        model.reset(len(prompts),arm)
    elif control=='shuffle':
        model.u = model.u.roll(1,0)
        model.x = model.x.roll(1,0)
    elif control=='wrong':
        # Permute the initial states within each set of eight names, preserving the suffix.
        # Change only one side of each cross-context comparison.
        for tensor in [model.u,model.x,model.v,model.ahp,model.rc,*model.hist]:
            half = tensor[:,:32].reshape(len(tensor),4,8)
            half.copy_(half.roll(1,2))
    elif control!='intact':
        raise ValueError(control)
    for i,tok in enumerate(tails,1):
        count,_ = model.frame(tok)
        if i in GAPS:
            out.append(count[model.c.sl_ctx].T/12)
    raw = torch.stack(out,1).cpu().numpy().reshape(8,8,7,1028)
    assert np.isfinite(raw).all()
    result = compare(raw.astype(float))
    result['saturated'] = float((raw>=1/3).mean())
    if model.gates:
        gate = torch.stack(model.gates)
        result['gate']=[gate.mean().item(),gate.std().item()]
    return raw,result


def main():
    ck,root,device,arms,*seeds = sys.argv[1:]
    torch.set_num_threads(1)
    for seed in map(int,seeds):
        assert 201 <= seed <= 205
        d = Path(root)/str(seed)
        d.mkdir(exist_ok=True,parents=True)
        model = Cortex(seed,ck,device)
        for arm in arms:
            start = time.time()
            raw,r = delay(model,arm)
            if arm=='A':
                ref = np.load(Path(ck)/str(seed)/'base.npz')['rates']
                r['cpu_equal'] = float((raw==ref).mean())
                r['max_acc_diff'] = float(np.max(np.abs(np.array(r['all']['accuracy'])-
                    compare(ref.astype(float))['all']['accuracy'])))
            np.savez_compressed(d/(arm+'.npz'),rates=raw)
            (d/(arm+'.json')).write_text(json.dumps(r))
            print(seed,arm,round(time.time()-start,2),r.get('cpu_equal'),r.get('max_acc_diff'),
                  np.round(r['all']['accuracy'],3),flush=True)


if __name__=='__main__':
    main()
