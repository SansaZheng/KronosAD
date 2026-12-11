"""Invented data only. These checks are not financial performance results."""
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from benchmarks.models import Preprocessor, make_adapter
from knowledge_boundary.core import (correctness,prior_adjusted_score,choose_threshold,threshold_value,
    cubic_basis,SplineKANProbe,CNNProbe,ScoreProbe,Standardizer,extract_state,fit_probe,predict_logits)
from knowledge_boundary.data import group_roles,sample_indices,tab_roles
from knowledge_boundary.experiment import save_probe,load_probe

torch.set_num_threads(1)


def test_archive_requires_explicit_full_pinned_source_commit(tmp_path,monkeypatch):
    from knowledge_boundary.core import source_commit
    monkeypatch.delenv('KB_SOURCE_COMMIT',raising=False)
    with pytest.raises(ValueError,match='archive requires'):source_commit(tmp_path)
    monkeypatch.setenv('KB_SOURCE_COMMIT','short')
    with pytest.raises(ValueError,match='full lowercase'):source_commit(tmp_path)
    monkeypatch.setenv('KB_SOURCE_COMMIT','a'*40)
    assert source_commit(tmp_path)=='a'*40


def test_source_commit_rejects_mismatched_checkout(tmp_path,monkeypatch):
    from knowledge_boundary.core import source_commit
    import subprocess
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**k:'b'*40+'\n')
    monkeypatch.setenv('KB_SOURCE_COMMIT','a'*40)
    with pytest.raises(ValueError,match='differs'):source_commit(tmp_path)


def test_correctness_is_not_anomaly_membership():
    np.testing.assert_array_equal(correctness([0,1,1,0],[.1,.1,2,2],1),[1,0,1,0])
    with pytest.raises(ValueError):correctness([0,-1],[.1,2],1)


def test_reference_score_covers_tp_tn_fp_fn_without_reference_at_inference():
    score=prior_adjusted_score([20,-20,20,-20],.5,[.1,.1,2,2],1)
    np.testing.assert_array_equal(score>.5,[0,1,1,0])


def test_validation_f1_and_missing_positive_rule():
    record=choose_threshold([0,1,1,0],[.1,.8,.9,.2])
    assert record['threshold']==.8 and record['validation_f1']==1
    record=choose_threshold([0,0],[.1,.2]);assert record['threshold'] is None
    assert np.isinf(threshold_value(record))


def test_spline_partition_and_parameter_gradients():
    model=SplineKANProbe(4,3)
    x=torch.linspace(-8,8,101).reshape(-1,1).expand(-1,3).requires_grad_(True)
    b=cubic_basis(x,model.knots)
    torch.testing.assert_close(b.sum(-1),torch.ones_like(x),atol=2e-6,rtol=2e-6)
    assert b.shape==(101,3,8) and torch.isfinite(b).all()
    (b*torch.randn_like(b)).sum().backward();assert torch.isfinite(x.grad).all()


def test_group_split_has_no_shared_sequences_and_minimum_stock_cohorts():
    groups=np.repeat(np.arange(5),160);roles=group_roles(groups)
    sets=[set(groups[roles==role]) for role in ('pot','boundary_fit','validation')]
    assert list(map(len,sets))==[2,2,1]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    np.testing.assert_array_equal(roles,group_roles(groups))


def test_tabformer_time_partition_ignores_reference_labels():
    d=pd.DataFrame({'Year':[2016,2017,2017,2017,2018],'Month':[12,1,8,12,1],'Is Fraud?':['Yes']*5})
    expected=['base_train','pot','boundary_fit','validation','test']
    assert tab_roles(d).tolist()==expected
    d['Is Fraud?']='No';assert tab_roles(d).tolist()==expected


def test_sampler_has_no_target_argument_and_unique_deterministic_positions():
    idx=sample_indices(10000,50,42)
    assert len(np.unique(idx))==50 and np.array_equal(idx,sample_indices(10000,50,42))


def test_fixed_fitting_normalizer_does_not_clip_using_test_statistics():
    normalizer=Standardizer().fit(np.arange(120).reshape(10,3,4))
    old=normalizer.center.copy();z=normalizer.transform(np.ones((1,3,4))*1e9)
    assert (z==8).all();np.testing.assert_array_equal(old,normalizer.center)


@pytest.mark.parametrize('kind',['score','cnn','kan'])
def test_probe_serialization_preserves_logits(tmp_path,kind):
    torch.manual_seed(8)
    layers,dimensions=4,8
    model={'score':ScoreProbe,'cnn':lambda:CNNProbe(layers,dimensions),'kan':lambda:SplineKANProbe(layers,dimensions)}[kind]().eval()
    h=torch.randn(11,layers,dimensions);aux=torch.randn(11,3)
    before=model(None if kind=='score' else h,aux)
    path=tmp_path/'probe.pt';save_probe(path,model,layers,dimensions);restored=load_probe(path,'cpu')
    torch.testing.assert_close(before,restored(None if kind=='score' else h,aux),rtol=0,atol=0)


def tiny_weights(path):
    from model.kronos import Kronos
    config=dict(s1_bits=2,s2_bits=2,n_layers=2,d_model=8,n_heads=2,ff_dim=16,
        ffn_dropout_p=.2,attn_dropout_p=0.,resid_dropout_p=.2,token_dropout_p=0.,learn_te=True)
    torch.manual_seed(100);model=Kronos(**config);model.save_pretrained(path)
    return path


def test_hidden_capture_matches_original_unclipped_reconstruction(tmp_path):
    path=tiny_weights(tmp_path/'weights')
    prep=Preprocessor().fit(np.random.default_rng(1).normal(size=(20,4)))
    model=make_adapter(4,path,42,random_backbone=True).eval()
    x=np.random.default_rng(2).normal(size=(10,4));x[0,0]=1e5
    score,h=extract_state(Namespace(model=model),prep,x,'cpu')
    z=prep.transform(x)
    with torch.inference_mode():expected=((z.astype(np.float64)-model(torch.as_tensor(z)).numpy())**2).mean(1)
    np.testing.assert_array_equal(score,expected)
    assert h.shape==(10,2,8) and score[0]>1e8


def test_single_correctness_class_is_explicit_no_learnable_boundary():
    model,losses=fit_probe(ScoreProbe(),None,np.zeros((10,3),np.float32),np.ones(10),42,2,'cpu')
    assert losses[0]['status']=='one_class_correctness_no_learnable_boundary'
    assert np.isfinite(predict_logits(model,None,np.zeros((2,3),np.float32),'cpu')).all()


def test_end_to_end_all_recipes_sealed_before_any_test_target_access(tmp_path,monkeypatch):
    from knowledge_boundary import experiment as ex
    root=tmp_path/'result';weight=tiny_weights(tmp_path/'weights')
    monkeypatch.setattr(ex,'weights',lambda _:weight)
    def prepare(name,folder,data_root):
        folder.mkdir(parents=True);rng=np.random.default_rng(4)
        def draw(n):
            x=rng.normal(size=(n,4)).astype(np.float32);y=(np.linalg.norm(x,axis=1)>2.4).astype(np.int8)
            return x,y
        for role in ['base_train','pot','boundary_fit']:
            x,y=draw(300);payload={'X':x,'index':np.arange(300),'groups':np.arange(300)//20}
            if role=='boundary_fit':payload['y']=y
            for seed in (42,43,44):np.savez_compressed(folder/f'{role}_{seed}.npz',**payload)
        meta={'feature_count':4}
        for role in ['validation','test']:
            x,y=draw(320);x.tofile(folder/f'{role}.x.f32');y.tofile(folder/f'{role}.y.i8')
            (np.arange(320,dtype=np.int64)//20).tofile(folder/f'{role}.groups.i64')
            meta[role]={'rows':320}
        (folder/'manifest.json').write_text(json.dumps(meta))
    monkeypatch.setattr(ex.data,'prepare',prepare)
    original=ex.data.full;access=[]
    def guarded(folder,role,targets=False,groups=False):
        if role=='test' and targets:
            assert (root/'test_label_gate.json').exists()
            assert len(list(root.glob('runs/*/*/test_scores.npz')))==6
            gate=json.loads((root/'test_label_gate.json').read_text())
            assert len(gate['recipes'])==6;access.append(1)
        return original(folder,role,targets,groups)
    monkeypatch.setattr(ex.data,'full',guarded)
    args=Namespace(output=root,dataset='sd_stock',device='cpu',threads=1,batch_size=64,
        seeds=[42,43,44],base_steps=2,cnn_steps=2,kan_steps=2,data_root=tmp_path,keep_inputs=False,phase='benchmark')
    ex.run(args)
    assert len(access)==1
    complete=json.loads((root/'complete.json').read_text())
    assert complete['method_records']==21 and complete['backbone_fits']==6
    assert len(list((root/'cohort_indices').glob('*.npz')))==9
    assert not (root/'input').exists()
    from knowledge_boundary import verify as audit
    monkeypatch.setattr(audit,'WEIGHT_SHA',ex.file_hash(weight/'model.safetensors'))
    # Tiny synthetic weights are intentionally distinct from benchmark weights.
    import shutil
    shutil.copytree(weight,root/'weights/Kronos-mini')
    result=audit.verify(root)
    assert result['records_verified']==21 and len(result['checkpoint_replay'])==6
