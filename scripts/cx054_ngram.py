"""Training-matched baselines; no weights updated."""
from cx054_audit import *
import re
def run(s):
    c3=np.zeros((101,101,101),dtype='int64')
    c2=np.zeros((101,101),dtype='int64')
    c1=np.zeros((101,),dtype='int64')
    gen=t.stream(C,t.corpus(C,'train')[0],s)
    seen=set()
    for batch in range(2500):
        x=next(gen).numpy()
        np.add.at(c3,(x[:-2],x[1:-1],x[2:]),1)
        np.add.at(c2,(x[:-1],x[1:]),1)
        np.add.at(c1,x[1:],1)
        for line in x.T[25:]:
            seen.update(re.findall(r'\b[a-z]{3}\b',bytes(line.astype('uint8')+26).decode()))
    assert c1.sum()==10000000 and c1[:6].sum()==0
    p1=(c1+.5)/(c1.sum()+50.5)
    p2=(c2+10*p1)/(c2.sum(-1,keepdims=True)+10)
    p3=(c3+10*p2)/(c3.sum(-1,keepdims=True)+10)
    data={}
    for key,text in texts.items():
        if key=='alice_train':continue
        v=np.array(C.encode_ids(text))
        u=p1[v[1:]]
        b=p2[v[:-1],v[1:]]
        tri=np.r_[b[0],p3[v[:-2],v[1:-1],v[2:]]]
        data[key]=[-float(np.log2(k).mean()) for k in (u,b,tri)]
    data['eos_count']=int(c1[1])
    data['novel']=sorted(set('o'+i+j for i in 'abefgikmptuxyz' for j in 'qvxzk')-seen)
    put('ngram'+str(s),data)
    print(s,data['alice_heldout'],data['sherlock_ch1'])
if __name__=='__main__':run(int(sys.argv[3]))
