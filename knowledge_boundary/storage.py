"""Lossless byte-shuffled score NPZs; no quantization or score recomputation.

Adjacent floating point exponents compress poorly when interleaved with
mantissas. Store their byte lanes contiguously and reverse the permutation
on read. Old ordinary NPZ files remain readable.
"""
import json
import numpy as np
from scipy.special import expit,logit


def save_prediction_scores(path,base,logits,prior,threshold,expected):
    """Store actual float32 probe logits, not redundant float64 sigmoid arrays.

    Scoring is the same frozen inference formula. Verify equality before
    discarding redundant arrays; never quantize model logits or base scores.
    """
    context={'prior':float(prior),'threshold':float(threshold)}
    arrays={'base':base,'__correctness_logits_v1__':np.frombuffer(json.dumps(context).encode(),dtype=np.uint8)}
    alarm=base>=threshold
    for name,value in logits.items():
        assert value.dtype==np.float32
        p=expit(value.astype(np.float64)+logit(np.clip(prior,1e-6,1-1e-6)))
        score=np.where(alarm,p,1-p)
        np.testing.assert_array_equal(score,expected[name])
        arrays[name]=value
    save_scores(path,**arrays)


def save_scores(path, **arrays):
    metadata={};payload={}
    for name,value in arrays.items():
        value=np.ascontiguousarray(value)
        if value.dtype.hasobject:raise ValueError('Object arrays are forbidden')
        metadata[name]={'dtype':value.dtype.str,'shape':list(value.shape)}
        payload[name]=value.view(np.uint8).reshape(-1,value.dtype.itemsize).T.copy()
    payload['__byte_shuffle_v1__']=np.frombuffer(json.dumps(metadata,sort_keys=True).encode(),dtype=np.uint8)
    np.savez_compressed(path,**payload)


class ScoreArchive:
    def __init__(self,path):
        self.archive=np.load(path,allow_pickle=False)
        self.metadata=(json.loads(self.archive['__byte_shuffle_v1__'].tobytes())
                       if '__byte_shuffle_v1__' in self.archive.files else None)
    def __enter__(self):return self
    def __exit__(self,*args):self.archive.close()
    def __getitem__(self,name):
        a=self.raw(name)
        if name not in ('base','__correctness_logits_v1__') and '__correctness_logits_v1__' in self.archive.files:
            context=json.loads(self.raw('__correctness_logits_v1__').tobytes())
            p=expit(a.astype(np.float64)+logit(np.clip(context['prior'],1e-6,1-1e-6)))
            return np.where(self.raw('base')>=context['threshold'],p,1-p)
        return a
    def raw(self,name):
        a=self.archive[name]
        if self.metadata is None:return a
        m=self.metadata[name]
        return a.T.copy().reshape(-1).view(np.dtype(m['dtype'])).reshape(m['shape'])


def load_scores(path):return ScoreArchive(path)
