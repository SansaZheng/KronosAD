"""Actual TabFormer feature-shape qualification, not a performance experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.models import Preprocessor,AdapterDetector
from scripts.data.transaction_data import iter_table
from .data import tab_features
from .core import CNNProbe,extract_state,save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    a=p.parse_args();torch.set_num_threads(4)
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
    frame=next(iter_table('tabformer',chunksize=1024,nrows=1024,low_memory=False))
    x=tab_features(frame)
    assert x.shape==(1024,48) and np.isfinite(x).all()
    prep=Preprocessor().fit(x)
    base=AdapterDetector(a.weights,42,device=a.device,steps=1).fit(prep.transform(x))
    score,h=extract_state(base,prep,x,a.device)
    probe=CNNProbe(h.shape[1],h.shape[2]).to(a.device)
    value=probe(torch.as_tensor(h,device=a.device),torch.zeros((len(h),3),device=a.device))
    value.mean().backward()
    assert np.isfinite(score).all() and torch.isfinite(value).all()
    peak=torch.cuda.max_memory_allocated()/2**30 if a.device=='cuda' else None
    if peak is not None:assert peak*1.15<6,'Measured peak exceeds declared6GB smoke budget'
    save_json(a.output,{'status':'passed','role':'actual_shape_qualification_not_financial_metrics',
                         'source':'first1024 native TabFormer records; reference label not used',
                         'input_shape':list(x.shape),'hidden_shape':list(h.shape),'gpu_peak_gb':peak,
                         'gpu_declared_gb':6,'label_access':False})


if __name__=='__main__':main()
