"""Independent stored-evidence audit, with NumPy implementations of metrics.

Does not refit models or select anything from test results. Optional CPU replay
checks 128 predetermined source-order rows against saved predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .core import file_hash,save_json,score_features,prior_adjusted_score,predict_logits,extract_state
from .experiment import WEIGHT_SHA,load_fitted


def independent_metrics(y,score,threshold):
    y=np.asarray(y);score=np.asarray(score,dtype=np.float64)
    if y.ndim!=1 or y.shape!=score.shape or not np.isin(y,[0,1]).all() or not np.isfinite(score).all():
        raise ValueError('Invalid test reference/score vectors')
    t=np.inf if threshold is None else threshold;alarm=score>=t
    tp=int(np.count_nonzero(alarm&(y==1)));fp=int(np.count_nonzero(alarm&(y==0)))
    fn=int(np.count_nonzero(~alarm&(y==1)));tn=int(np.count_nonzero(~alarm&(y==0)))
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
    result={'evaluated':len(y),'unknown_excluded':0,'positives':int(y.sum()),'prevalence':float(y.mean()),
            'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':p,'recall':r,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            'fpr':fp/(fp+tn) if fp+tn else None,'alarm_fraction':float(alarm.mean())}
    positive=int(y.sum());negative=len(y)-positive
    if positive and negative:
        order=np.argsort(-score,kind='stable');values=score[order];target=y[order]
        ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
        total=ends+1;true=np.cumsum(target,dtype=np.int64)[ends];false=total-true
        precision=true/total;recall=true/positive
        result['average_precision']=float(np.sum(np.diff(np.r_[0,true])*precision)/positive)
        result['pr_auc_trapezoid']=float(np.trapezoid(np.r_[1.,precision],np.r_[0.,recall]))
        result['roc_auc']=float(np.trapezoid(np.r_[0.,true/positive],np.r_[0.,false/negative]))
    else:result.update(average_precision=None,pr_auc_trapezoid=None,roc_auc=None)
    return result


def independent_best_threshold(y,scores):
    y=np.asarray(y);s=np.asarray(scores)
    if not y.sum():return None,0.
    order=np.argsort(-s,kind='stable');target=y[order];values=s[order]
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(y)-1]
    tp=np.cumsum(target,dtype=np.int64)[ends]
    f=2*tp/(ends+1+int(y.sum()))
    best=np.flatnonzero(np.isclose(f,f.max(),atol=1e-12,rtol=0))[0]
    return float(values[ends[best]]),float(f[best])


def check_equal(actual,expected,label):
    if actual is None or expected is None:
        if actual is not expected:raise AssertionError((label,actual,expected))
    elif not np.isclose(actual,expected,rtol=1e-7,atol=1e-10):
        raise AssertionError((label,actual,expected))


def replay(directory,root,features):
    fitted=load_fitted(directory,root/'weights'/'Kronos-mini','cpu')
    r=fitted.recipe;d=r['pot']['threshold']
    s,h=extract_state(fitted.detector,fitted.prep,features,'cpu')
    hh=fitted.hidden_norm.transform(h);aa=fitted.aux_norm.transform(score_features(s,d))
    values={'base':s}
    probes={'compact_boundary':(fitted.compact_probe,hh[:,:,r['selected_dimensions']])}
    if r['backbone']=='kronos':probes.update(score_boundary=(fitted.score_probe,None),full_hidden_boundary=(fitted.full_probe,hh))
    for name,(probe,states) in probes.items():
        values[name]=prior_adjusted_score(predict_logits(probe,states,aa,'cpu'),r['prior_correctness'],s,d)
    errors={}
    with np.load(directory/'test_scores.npz',allow_pickle=False) as saved:
        for name,value in values.items():
            expected=saved[name][:len(value)]
            np.testing.assert_allclose(value,expected,rtol=5e-4,atol=2e-5,err_msg=str(directory/name))
            errors[name]={'max_absolute_difference':float(np.max(np.abs(value-expected))),
                          'rows_replayed':len(value),'rtol':5e-4,'atol':2e-5}
    return errors


def verify(root,replay_models=True):
    root=Path(root);start=time.monotonic();torch.set_num_threads(2)
    complete=json.loads((root/'complete.json').read_text());runtime=json.loads((root/'runtime.json').read_text())
    if complete['phase']!='benchmark' or complete['method_records']!=21:raise ValueError('Not a complete three-seed benchmark')
    if file_hash(root/'weights/Kronos-mini/model.safetensors')!=WEIGHT_SHA:raise AssertionError('Weight provenance mismatch')
    gate=json.loads((root/'test_label_gate.json').read_text())
    assert gate['all_recipes_frozen_before_test_target_access'] is True
    assert gate['test_labels_used_to_select_any_recipe'] is False and len(gate['recipes'])==6
    with np.load(root/'test_reference.npz',allow_pickle=False) as f:y,groups=f['y'],f['groups']
    with np.load(root/'audit_test_features.npz',allow_pickle=False) as f:audit=f['X']
    records=json.loads((root/'records.json').read_text());assert len(records)==21
    expected={(seed,bone,method) for seed in (42,43,44) for bone,methods in [('kronos',['base_pot','base_validation_threshold','score_boundary','full_hidden_boundary','compact_boundary']),('random',['base_pot','compact_boundary'])] for method in methods}
    assert {(r['seed'],r['backbone'],r['method']) for r in records}==expected
    replays={};metric_checks=0
    for folder,sha in gate['recipes'].items():
        directory=root/folder;assert file_hash(directory/'recipe.json')==sha
        recipe=json.loads((directory/'recipe.json').read_text())
        assert recipe['base_training_label_access'] is False and recipe['pot_label_access'] is False
        for name,digest in recipe['checkpoint_hashes'].items():assert file_hash(directory/name)==digest,(folder,name)
        pot=recipe['pot']
        with np.load(directory/'pot_evidence.npz',allow_pickle=False) as f:s=f['scores']
        check_equal(float(np.quantile(s,.85)),pot['initial_threshold'],'POT u')
        assert len(s)==pot['n_calibration'] and int((s>pot['initial_threshold']).sum())==pot['n_peaks']
        tail=pot['n_peaks']/pot['n_calibration'];shape=pot['shape'];scale=pot['scale']
        factor=-np.log(pot['risk']/tail) if abs(shape)<1e-10 else np.expm1(-shape*np.log(pot['risk']/tail))/shape
        check_equal(pot['initial_threshold']+scale*factor,pot['threshold'],'POT quantile formula')
        with np.load(directory/'boundary_fit_evidence.npz',allow_pickle=False) as f:
            c=((f['base_scores']>=pot['threshold'])==f['reference_label']).astype(np.int8)
            np.testing.assert_array_equal(c,f['correctness']);check_equal(float(c.mean()),recipe['prior_correctness'],'correctness prior')
        with np.load(directory/'validation_evidence.npz',allow_pickle=False) as f:
            vy=f['y'];base=f['base']
            for key in ['score_boundary','full_hidden_boundary','compact_boundary']:
                logits=f[{'score_boundary':'score_logits','full_hidden_boundary':'full_logits','compact_boundary':'compact_logits'}[key]]
                values=prior_adjusted_score(logits,recipe['prior_correctness'],base,pot['threshold'])
                np.testing.assert_allclose(values,f[key],rtol=0,atol=1e-12)
            for key,threshold in recipe['thresholds'].items():
                if key=='base_pot':continue
                score=f['base' if key=='base_validation_threshold' else key]
                t,metric=independent_best_threshold(vy,score)
                check_equal(t,threshold['threshold'],key+' validation threshold')
                check_equal(metric,threshold['validation_f1'],key+' validation F1')
        selected=next((x for x in recipe['k_candidates'] if x['near_full_qualified']),recipe['k_candidates'][-1])
        assert selected['k']==recipe['selected_k']
        if replay_models:replays[folder]=replay(directory,root,audit)
        with np.load(directory/'test_scores.npz',allow_pickle=False) as saved:
            rows=[r for r in records if r['seed']==recipe['seed'] and r['backbone']==recipe['backbone']]
            for r in rows:
                assert r['recipe_sha256']==sha and r['test_scores_sha256']==file_hash(directory/'test_scores.npz')
                score=saved['base' if r['method'].startswith('base_') else r['method']]
                result=independent_metrics(y,score,r['operating_point']['threshold'])
                for name,value in result.items():check_equal(value,r['metrics'][name],str((folder,r['method'],name)))
                metric_checks+=1
    return {'status':'passed','dataset':complete['dataset'],'source_commit':runtime['source_commit'],
            'records_verified':metric_checks,'test_rows':len(y),'test_groups':len(np.unique(groups)),
            'independent_numpy_metrics':True,'independent_validation_threshold_search':True,
            'checkpoint_and_score_hashes':True,'pot_formula_and_peak_counts':True,
            'frozen_recipe_hashes':True,'checkpoint_replay':replays,'seconds':time.monotonic()-start}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--no-replay',action='store_true')
    a=p.parse_args();v=verify(a.root,not a.no_replay);save_json(a.output,v)
    print(json.dumps({k:v[k] for k in ['status','dataset','records_verified','test_rows','seconds']},indent=2))
