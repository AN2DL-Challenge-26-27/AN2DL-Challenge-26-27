"""Partial-R2 ensemble: cross-fit proxy + matched full-model objective."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/final_ensemble'

def main():
    d=np.load(BASE/'classwise_v2/classwise_v2_data.npz',allow_pickle=False)
    X,T,y,fold=[d[k] for k in ('X','T','y','fold')]
    idx=d['r2_idx'][d['r2_ok']]; r=d['r2_oof'][d['r2_ok']]
    Z=np.concatenate([X[idx],(r/r.sum(1,keepdims=True))[:,None,:]],1)
    B=np.tile(np.array([.4,.2,.2,0,.2])[:,None],(1,10)); M=np.array([1.5]+[1.]*9)
    def score(y,p):
        cm=np.bincount(10*y+p.argmax(1),minlength=100).reshape(10,10)
        n=cm.sum(1); den=n+cm.sum(0)
        f=np.divide(2*cm.diagonal(),den,out=np.zeros(10),where=den>0)
        return f@n/n.sum(),f,cm
    def pred(x,w,m): return np.einsum('nmc,mc->nc',x,w)*m
    def proxy(x,w,m): return pred(x,w[:4]/w[:4].sum(0),m)
    bp=proxy(X,B,M); bz=pred(Z,B,M)
    a=score(y,bp)[0]; b=score(y[idx],bz)[0]
    assert np.array_equal(pred(T,B,M).argmax(1),d['baseline']), 'Run28 baseline mismatch'
    print('Baseline proxy/full subset:',a,b,'subset fold counts:',np.bincount(fold[idx],minlength=5))
    out=BASE/'classwise_v3/results'; out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,focus,cal,shrink in [('F14_class0',[0],True,.5),('F15_class67',[6,7],True,.5),('F16_focus',[0,5,6,7],True,.5),('F17_focus_conservative',[0,5,6,7],True,.25)]:
        hp=np.zeros_like(bp); hz=np.zeros_like(bz); ws=[]; ms=[]
        for f in range(5):
            tr=fold!=f; sr=tr[idx]; w=B.copy(); m=M.copy()
            def objective(w,m):
                v=score(y[tr],proxy(X[tr],w,m))[0]
                if sr.any(): v=.5*v+.5*score(y[idx][sr],pred(Z[sr],w,m))[0]
                return v-.15*np.mean((w-B)**2)-.15*np.mean(np.log(m/M)**2)
            best=objective(w,m)
            for _ in range(3):
                for c in focus:
                    for i in range(5):
                        for j in range(i+1,5):
                            if j==4 and not sr.any(): continue
                            for delta in (-.1,-.05,-.025,.025,.05,.1):
                                q=w.copy(); q[i,c]+=delta; q[j,c]-=delta
                                if q[:,c].min()<-1e-9 or abs(q[:,c]-B[:,c]).max()>.2+1e-9 or not .1-1e-9<=q[4,c]<=.3+1e-9: continue
                                v=objective(q,m)
                                if v>best+1e-10: w=q; best=v
                    if cal:
                        for v in (.85,.9,.95,1,1.05,1.1,1.15):
                            q=m.copy(); q[c]=M[c]*v; val=objective(w,q)
                            if val>best+1e-10: m=q; best=val
            w=B+shrink*(w-B); m=M*(m/M)**shrink
            hp[~tr]=proxy(X[~tr],w,m); hz[~sr]=pred(Z[~sr],w,m)
            ws.append(w); ms.append(m)
        w=np.mean(ws,0); m=np.exp(np.mean(np.log(ms),0)); p=pred(T,w,m); p/=p.sum(1,keepdims=True)
        path=out/name; path.mkdir(exist_ok=True)
        pd.DataFrame({'id':d['ids'],'label':p.argmax(1)}).to_csv(path/'submission.csv',index=False)
        np.save(path/'test_probabilities.npy',p)
        pd.DataFrame(w.T,columns=['Run27','Run21','Run17','P1','R2']).assign(multiplier=m).to_csv(path/'weights.csv',index_label='class')
        pd.DataFrame({'class':range(10),'proxy_base':score(y,bp)[1],'proxy_cv':score(y,hp)[1],'subset_base':score(y[idx],bz)[1],'subset_cv':score(y[idx],hz)[1]}).to_csv(path/'class_f1.csv',index=False)
        row=dict(name=name,proxy_f1=score(y,hp)[0],proxy_delta=score(y,hp)[0]-a,subset_f1=score(y[idx],hz)[0],subset_delta=score(y[idx],hz)[0]-b,changes=int((p.argmax(1)!=d['baseline']).sum()))
        rows.append(row); print(row,flush=True)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    audit=out/'audit'; audit.mkdir(exist_ok=True)
    names=['Run27','Run21','Run17','P1','R2']
    for tag,x,yy,base in [('proxy',X,y,bp),('subset',Z,y[idx],bz)]:
        records=[]; err=base.argmax(1)!=yy
        for i in range(x.shape[1]):
            s,f,cm=score(yy,x[:,i]); pd.DataFrame(cm).to_csv(audit/f'{tag}_{names[i]}_confusion.csv',index=False)
            for c in range(10):
                mask=yy==c; correct=x[:,i].argmax(1)==yy
                records.append(dict(model=names[i],label=c,support=int(mask.sum()),f1=f[c],rescued=int((mask&err&correct).sum()),new_errors=int((mask&~err&~correct).sum())))
        pd.DataFrame(records).to_csv(audit/f'{tag}_models.csv',index=False)
        pd.DataFrame(score(yy,base)[2]).to_csv(audit/f'{tag}_baseline_confusion.csv',index=False)
    print('Saved:',out)
if __name__=='__main__': main()
