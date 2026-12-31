"""Bio 0.5.3 frozen batched spiking inference. Rows = neurons, columns = episodes."""
from pathlib import Path
import torch
from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate

# Recurrent gain, short-term plasticity, novelty gate.
ARMS = dict(A=(0,0,0), B=(1,0,0), C=(0,1,0), D=(0,0,1),
            E=(1,1,0), F=(0,1,1), G=(1,1,1))


def in_slice(ids, sl):
    return (ids >= sl.start) & (ids < sl.stop)


class Cortex:
    def __init__(self, seed, checkpoints, device):
        torch.manual_seed(seed)
        c = Bio05CorticoIndexSubstrate(Bio05Config(seed=seed,device='cpu')).cortex
        snap = torch.load(Path(checkpoints)/str(seed)/'complete.pt',map_location='cpu',weights_only=True)
        self.device, self.c, self.codec = device,c,c.codec
        self.n, self.s, self.f = c.n_total,c.sl_ctx_slow,c.sl_ctx_fast
        self.ns = self.s.stop-self.s.start
        self.embedding = self.codec.in_table(device)
        self.beta,self.bias,self.theta,self.ref = [v.to(device)[:,None] for v in
            (snap['beta'],snap['b_bias'],snap['theta'],c.ref_dur)]
        # Estimate novelty from the frozen, locally learned training-rate trace.
        r = snap['r_bar'][self.f].to(device)
        self.rare = ((r.mean()-r)/(r.std()+1e-6)).clamp(-2,2)[:,None]
        src, dst = c.syn_src, c.syn_dst
        recurrent = in_slice(src,self.s) & in_slice(dst,self.s)
        aff = (in_slice(src,self.f)|in_slice(src,c.sl_char_in)) & in_slice(dst,self.s)
        assert not (aff & recurrent).any()
        # Concatenate delay taps. Only recurrent slow sources use the STP release history.
        row = dst + (~c.syn_is_exc).long()*self.n
        row[aff] = 2*self.n+dst[aff]-self.s.start
        row[recurrent] = 2*self.n+self.ns+dst[recurrent]-self.s.start
        col = (c.syn_delay-1)*(self.n+self.ns)+src
        col[recurrent] += self.n-self.s.start
        shape = (2*(self.n+self.ns), c.cfg.d_max*(self.n+self.ns))
        self.mat = torch.sparse_coo_tensor(torch.stack([row,col]),snap['syn_w'],shape).coalesce().to_sparse_csr().to(device)

    def reset(self, b, arm):
        self.gain,self.stp,self.gate = ARMS[arm]
        self.v = torch.zeros(self.n,b,device=self.device)
        self.ahp = torch.zeros_like(self.v)
        self.rc = torch.zeros_like(self.v,dtype=torch.int32)
        self.hist = [torch.zeros(self.n+self.ns,b,device=self.device) for _ in range(self.c.cfg.d_max)]
        self.clear_stp()
        self.gates = []
        self.previous_fast = torch.zeros_like(self.v[self.f])

    def clear_stp(self):
        self.u = torch.zeros_like(self.v[self.s])
        self.x = torch.ones_like(self.u)

    def frame(self, tokens, active=None):
        c, cfg = self.c,self.c.cfg
        ext = torch.zeros_like(self.v)
        ext[c.sl_char_in] = self.embedding[tokens].T
        ext[c.sl_ep] = cfg.ep_extra_bg
        count = torch.zeros_like(self.v)
        first = torch.full_like(self.v[c.sl_char_out],12.)
        for t in range(12):
            exc,inh,aff,rec = torch.sparse.mm(self.mat,torch.cat(self.hist)).split(
                [self.n,self.n,self.ns,self.ns])
            if self.gate:
                fast = self.hist[0][self.f]
                novelty = (fast*self.rare).sum(0)/fast.sum(0).clamp_min(1)
                if hasattr(self,'calibration'):
                    gate = torch.sigmoid((self.previous_fast*self.calibration).sum(0)+.5)
                else:
                    gate = torch.sigmoid(3*novelty+0.5)
                self.gates.append(gate)
                aff = aff*gate
            exc[self.s] += aff + rec*(1.8 if self.gain else 1.)
            exc = cfg.kappa_nmda*torch.tanh(exc/cfg.kappa_nmda)
            inh = cfg.kappa_inh*torch.tanh(inh/cfg.kappa_inh)
            prev = self.hist[0][c.sl_ctx]
            inh[c.sl_ctx] += (prev.sum(0)-prev)*(cfg.w_ctx_comp/10.)
            v = (self.beta*self.v+exc-inh+ext+self.bias-self.ahp).clamp(cfg.v_min,cfg.v_max)
            if active is not None:
                v = v*active
            refractory = self.rc>0
            spike = ((v>=self.theta)&~refractory).float()
            self.v = v.masked_fill(refractory | spike.bool(),0.)
            self.rc = torch.where(spike.bool(), self.ref,(self.rc-1).clamp_min(0))
            self.ahp = c.beta_ahp*self.ahp+cfg.alpha_ahp*spike
            release = spike[self.s]
            if self.stp:
                # One u,x pair per presynaptic neuron. First impulse has unit gain.
                release = release*(1+2*self.u)*self.x
                self.u = .994*self.u + .22*(1-self.u)*spike[self.s]
                self.x = (self.x+.02*(1-self.x)-.10*release).clamp(0,1)
            self.hist = [torch.cat((spike,release))]+self.hist[:-1]
            count += spike
            first = torch.where((first>t)&spike[c.sl_char_out].bool(),float(t),first)
        self.previous_fast = count[self.f]/12
        return count,first

    def feed(self, strings, arm):
        encoded = [self.codec.encode_ids(s) for s in strings]
        self.reset(len(strings),arm)
        width = max(map(len,encoded))
        batch = torch.tensor([[-1]*(width-len(r))+r for r in encoded],device=self.device).T
        for tokens in batch:
            count,first = self.frame(tokens.clamp_min(0),tokens>=0)
        return count,first
