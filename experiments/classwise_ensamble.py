"""CPU-only exploratory calibration; OOF proxy is not independent validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/final_ensemble'
OOF = BASE / 'oof'
COLS = [f'p{i}' for i in range(10)]
BASE_FACTOR = np.array([1.5]+[1.]*9)

def softmax(x):
    x = np.exp(x-x.max(1,keepdims=True)); return x/x.sum(1,keepdims=True)

def f1(y,p):
    cm = np.bincount(10*y+p.argmax(1), minlength=100).reshape(10,10)
    n=cm.sum(1); d=n+cm.sum(0)
    scores=np.divide(2*cm.diagonal(),d,out=np.zeros(10),where=d>0)
    return (scores@n)/n.sum(), scores

def predict(a,b,w,m):
    return ((1-w)*a+w*b)*m

def fit(a,b,y,mode):
    w=np.zeros(10); m=BASE_FACTOR.copy()
    def objective(w,m):
        return f1(y,predict(a,b,w,m))[0] - .015*np.mean(w**2) - .02*np.mean(np.log(m/BASE_FACTOR)**2)
    for _ in range(2):
        for c in range(10):
            if mode in ('blend','joint'):
                for v in [0,.025,.05,.1,.15]:
                    q=w.copy(); q[c]=v
                    if objective(q,m)>objective(w,m)+1e-10: w=q
            if mode in ('calibration','joint'):
                for v in [.9,.95,1,1.05,1.1]:
                    q=m.copy(); q[c]=BASE_FACTOR[c]*v
                    if objective(w,q)>objective(w,m)+1e-10: m=q
    return w,m

def main():
    df=pd.read_csv(OOF/'train_folds_v4.csv'); assert df.id.is_unique
    arrays=[]
    for name in ['run27','run21','run17']:
        x=np.load(OOF/f'{name}.npy',allow_pickle=False).astype(float)
        assert x.shape==(len(df),10) and np.isfinite(x).all(), name
        arrays.append(softmax(x))
    df[COLS]=.5*arrays[0]+.25*arrays[1]+.25*arrays[2]
    p=pd.concat([pd.read_csv(ROOT/f'results/runs/p1_dinov2_base_336_pseudo_fold{i}/val_predictions.csv').assign(p1_fold=i) for i in range(5)],ignore_index=True)
    assert p.id.is_unique
    d=df.merge(p[['id','original_label','p1_fold']+COLS],on='id',suffixes=('_a','_b'),validate='one_to_one')
    print('Matched:',len(d),'label conflicts:',(d.label!=d.original_label).sum())
    d=d[d.label==d.original_label].copy()
    a=d[[c+'_a' for c in COLS]].to_numpy(); b=d[[c+'_b' for c in COLS]].to_numpy(); b/=b.sum(1,keepdims=True)
    y=d.label.to_numpy(dtype=int); folds=d.fold.to_numpy()
    assert len(d)>100 and set(folds)==set(range(5))
    print('Proxy baseline:',f1(y,a*BASE_FACTOR)[0]); print('P1:',f1(y,b)[0])
    print(pd.DataFrame({'class':range(10),'support':np.bincount(y,minlength=10),'proxy_f1':f1(y,a*BASE_FACTOR)[1],'p1_f1':f1(y,b)[1]}).to_string(index=False))
    ref=pd.read_csv(BASE/'inputs/sample_submission.csv')
    test=[]
    for name in ['run28','p1']:
        folder=BASE/'inputs'/name; x=np.load(folder/'test_probabilities.npy',allow_pickle=False).astype(float); s=pd.read_csv(folder/'submission.csv')
        assert x.shape==(len(ref),10) and np.isfinite(x).all() and (x>=0).all() and np.allclose(x.sum(1),1,atol=1e-4)
        assert ref.id.is_unique and s.id.equals(ref.id)
        assert np.array_equal((x*(BASE_FACTOR if name=='run28' else 1)).argmax(1),s.label.to_numpy()),name
        test.append(x)
    for name,mode in [('F08_classwise_blend','blend'),('F09_classwise_calibration','calibration'),('F10_classwise_joint','joint')]:
        held=np.zeros_like(a); ws=[]; ms=[]
        for fold in range(5):
            tr=folds!=fold; va=~tr
            w,m=fit(a[tr],b[tr],y[tr],mode); held[va]=predict(a[va],b[va],w,m); ws.append(w); ms.append(m)
        score=f1(y,held)[0]; w=np.mean(ws,0)*.5; m=BASE_FACTOR*(np.mean(ms,0)/BASE_FACTOR)**.5
        probs=predict(*test,w,m); probs/=probs.sum(1,keepdims=True)
        out=BASE/'submissions'/name; out.mkdir(parents=True,exist_ok=True)
        ref.assign(label=probs.argmax(1))[['id','label']].to_csv(out/'submission.csv',index=False)
        np.save(out/'test_probabilities.npy',probs)
        info={'proxy_crossfit_f1':score,'proxy_baseline_f1':f1(y,a*BASE_FACTOR)[0],'p1_weights':w.tolist(),'multipliers':m.tolist(),'fold_weights':np.array(ws).tolist(),'fold_multipliers':np.array(ms).tolist(),'changes':int((probs.argmax(1)!=(test[0]*BASE_FACTOR).argmax(1)).sum()),'warning':'Proxy excludes DINOv2 Edoardo; teacher leakage; row order assumed from v4 CSV; crossfit score uses unshrunk fold parameters.'}
        (out/'settings.json').write_text(json.dumps(info,indent=2)); print(name,json.dumps(info,indent=2))

if __name__=='__main__': 
    main()
