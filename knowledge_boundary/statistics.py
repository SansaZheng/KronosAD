"""Paired seed/group uncertainty; groups are the resampling unit, not rows."""
import numpy as np


def group_counts(y,score,threshold,groups):
    y=np.asarray(y);groups=np.asarray(groups);score=np.asarray(score)
    keys,idx=np.unique(groups,return_inverse=True);g=len(keys)
    alarm=score>=(np.inf if threshold is None else threshold)
    result=np.stack([np.bincount(idx,weights=mask,minlength=g) for mask in
        [(~alarm)&(y==0),alarm&(y==0),(~alarm)&(y==1),alarm&(y==1)]],axis=1).astype(np.int64)
    return keys,result


def f1(counts):
    counts=np.asarray(counts);tp=counts[...,3];denom=2*tp+counts[...,1]+counts[...,2]
    return np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=np.float64),where=denom>0)


def paired_interval(before,after,seed=20261212,replicates=2000):
    before,after=np.asarray(before),np.asarray(after)
    if before.shape!=after.shape or before.ndim!=3:raise ValueError('Need matched seed x group x four counts')
    rng=np.random.default_rng(seed);s,g,_=before.shape;changes=[]
    for _ in range(replicates):
        seeds=rng.integers(0,s,s);groups=rng.integers(0,g,g)
        a=before[seeds][:,groups].sum(1);b=after[seeds][:,groups].sum(1)
        changes.append(float(np.mean(f1(b)-f1(a))))
    return {'delta_f1':float(np.mean(f1(after.sum(1))-f1(before.sum(1)))),
            'ci_low':float(np.quantile(changes,.025)),'ci_high':float(np.quantile(changes,.975)),
            'bootstrap_replicates':replicates,'seeds':s,'groups':g,
            'unit':'F1 fraction; paired hierarchical resampling of seeds and whole groups'}


def paired_permutation(before,after,seed=20261212,replicates=4096):
    before,after=np.asarray(before),np.asarray(after);s,g,_=before.shape
    observed=float(np.mean(f1(after.sum(1))-f1(before.sum(1))))
    exact=g<=17;total=2**g if exact else replicates;rng=np.random.default_rng(seed)
    hits=0
    for start in range(0,total,128):
        n=min(128,total-start)
        if exact:swap=((np.arange(start,start+n,dtype=np.uint64)[:,None]>>np.arange(g,dtype=np.uint64))&1).astype(bool)
        else:swap=rng.integers(0,2,size=(n,g)).astype(bool)
        select=swap[:,None,:,None]
        a=np.where(select,after[None],before[None]).sum(2)
        b=np.where(select,before[None],after[None]).sum(2)
        delta=np.mean(f1(b)-f1(a),axis=1)
        hits+=int(np.count_nonzero(np.abs(delta)>=abs(observed)-1e-12))
    p=hits/total if exact else (hits+1)/(total+1)
    return {'two_sided_p':float(p),'exact':exact,'permutations':total,
            'note':'Exchange before/after within whole groups, shared across paired seeds; exchangeability is an assumption.'}


def holm(pvalues):
    order=np.argsort(pvalues);out=np.zeros(len(pvalues));running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(pvalues)-rank)*pvalues[i]);out[i]=min(1.,running)
    return out.tolist()
