"""Paired retrospective comparison. No test target is opened until recipes seal.

All writes belong to the caller's output directory (CQ_OUTPUT_DIR in jobs).
Full row scores/labels/checkpoints remain private; only aggregates are published.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from anomaly.pot import POTThreshold
from benchmarks.evaluation import evaluate
from benchmarks.models import Preprocessor, AdapterDetector, make_adapter
from . import data
from .storage import save_scores,save_prediction_scores,load_scores
from .core import (Standardizer, ScoreProbe, CNNProbe, SplineKANProbe, ConstantProbe,
                   correctness, score_features, prior_adjusted_score, choose_threshold,
                   threshold_value, probe_metrics, fit_probe, predict_logits,
                   hidden_importance, extract_state, file_hash, save_json)

WEIGHT_REVISION='f4e68697d9d5aed55cef5c96aabc3376bcad9f81'
WEIGHT_SHA='a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c'
K_GRID=(1,2,4,8,16,32)


def weights(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for name in ('config.json','model.safetensors'):
        path=root/name
        if not path.exists():
            url=f'https://huggingface.co/NeoQuasar/Kronos-mini/resolve/{WEIGHT_REVISION}/{name}'
            temporary=path.with_suffix('.partial')
            with urllib.request.urlopen(url,timeout=90) as response,temporary.open('wb') as f:
                shutil.copyfileobj(response,f,2**20)
            temporary.replace(path)
    if file_hash(root/'model.safetensors')!=WEIGHT_SHA:raise ValueError('Pinned Kronos weight hash mismatch')
    return root


def collect(detector, prep, x, device, batch_size):
    scores=[];hidden=[]
    for start in range(0,len(x),batch_size):
        s,h=extract_state(detector,prep,x[start:start+batch_size],device)
        scores.append(s);hidden.append(h)
    return np.concatenate(scores),np.concatenate(hidden)


def save_probe(path,model,layers,dimensions):
    meta={'kind':type(model).__name__,'layers':layers,'dimensions':dimensions}
    if isinstance(model,ConstantProbe):meta['constant']=model.value
    torch.save({'meta':meta,'state':model.state_dict()},path)


def load_probe(path,device):
    saved=torch.load(path,map_location=device,weights_only=True);m=saved['meta']
    if m['kind']=='ConstantProbe':p=ConstantProbe(m['constant'])
    elif m['kind']=='ScoreProbe':p=ScoreProbe()
    elif m['kind']=='CNNProbe':p=CNNProbe(m['layers'],m['dimensions'])
    elif m['kind']=='SplineKANProbe':p=SplineKANProbe(m['layers'],m['dimensions'])
    else:raise ValueError('Unknown saved probe')
    p.load_state_dict(saved['state']);return p.to(device).eval()


@dataclass
class Fitted:
    detector:object
    prep:object
    hidden_norm:object
    aux_norm:object
    score_probe:object
    full_probe:object
    compact_probe:object
    recipe:dict
    path:Path


def fit_one(name,seed,random_backbone,inputs,output,weight_path,device,batch_size,
            base_steps=400,cnn_steps=250,kan_steps=150):
    started=time.monotonic();bone='random' if random_backbone else 'kronos'
    out=output/'runs'/f'seed{seed}'/bone;out.mkdir(parents=True,exist_ok=False)
    base=data.sample(inputs,'base_train',seed)
    if 'y' in base:raise ValueError('Base-fitting cache must not expose targets')
    prep=Preprocessor().fit(base['X']);prep.save(out/'preprocessing.npz')
    detector=AdapterDetector(weight_path,seed,random_backbone,device,base_steps).fit(prep.transform(base['X']))
    detector.save(out/'adapter.pt')
    if random_backbone:torch.save(detector.model.backbone.state_dict(),out/'random_backbone.pt')
    pot=data.sample(inputs,'pot',seed)
    if 'y' in pot:raise ValueError('POT cache must not expose targets')
    pot_scores=np.concatenate([detector.score(prep.transform(pot['X'][i:i+batch_size])) for i in range(0,len(pot['X']),batch_size)])
    threshold=POTThreshold.fit(pot_scores,initial_quantile=.85,risk=.01,min_peaks=20)
    np.savez_compressed(out/'pot_evidence.npz',scores=pot_scores,index=pot['index'],groups=pot['groups'])
    del base,pot;gc.collect()
    boundary=data.sample(inputs,'boundary_fit',seed)
    s_fit,h_fit=collect(detector,prep,boundary['X'],device,batch_size)
    c_fit=correctness(boundary['y'],s_fit,threshold.threshold);prior=float(c_fit.mean())
    hnorm=Standardizer().fit(h_fit);h_fit=hnorm.transform(h_fit);hnorm.save(out/'hidden_normalization.npz')
    anorm=Standardizer().fit(score_features(s_fit,threshold.threshold))
    aux_fit=anorm.transform(score_features(s_fit,threshold.threshold));anorm.save(out/'score_normalization.npz')
    layers,dimensions=h_fit.shape[1:]
    torch.manual_seed(seed+4000)
    score_probe,score_losses=fit_probe(ScoreProbe(),None,aux_fit,c_fit,seed+4000,cnn_steps,device)
    torch.manual_seed(seed+5000)
    full_probe,full_losses=fit_probe(CNNProbe(layers,dimensions),h_fit,aux_fit,c_fit,seed+5000,cnn_steps,device)
    importance=hidden_importance(full_probe,h_fit,c_fit,device,seed+5500)
    rank=np.argsort(-importance,kind='stable');top=rank[:max(K_GRID)]
    validation=data.full(inputs,'validation');v_y=data.full(inputs,'validation',targets=True)
    val_s=np.empty(len(validation),np.float64);val_aux=np.empty((len(validation),3),np.float32)
    val_h=np.empty((len(validation),layers,len(top)),np.float32);val_full=np.empty(len(validation),np.float32)
    for start in range(0,len(validation),batch_size):
        end=min(start+batch_size,len(validation))
        s,h=extract_state(detector,prep,validation[start:end],device)
        hh=hnorm.transform(h);aa=anorm.transform(score_features(s,threshold.threshold))
        val_s[start:end]=s;val_aux[start:end]=aa;val_h[start:end]=hh[:,:,top]
        val_full[start:end]=predict_logits(full_probe,hh,aa,device,batch_size)
    c_val=correctness(v_y,val_s,threshold.threshold)
    val_score=predict_logits(score_probe,None,val_aux,device,batch_size)
    full_stats=probe_metrics(c_val,val_full);candidates=[];chosen=None
    for k in (v for v in K_GRID if v <= dimensions):
        torch.manual_seed(seed+6000+k)
        probe,losses=fit_probe(SplineKANProbe(layers,k),h_fit[:,:,rank[:k]],aux_fit,c_fit,
                              seed+6000+k,kan_steps,device)
        prediction=predict_logits(probe,val_h[:,:,:k],val_aux,device,batch_size)
        stats=probe_metrics(c_val,prediction)
        qualified=(stats['balanced_accuracy'] is not None and full_stats['balanced_accuracy'] is not None
                   and stats['balanced_accuracy']>=full_stats['balanced_accuracy']-.01)
        candidates.append({'k':k,'validation_correctness':stats,'near_full_qualified':qualified,'training_losses':losses})
        chosen=(probe,prediction,k,qualified)
        if qualified:break
    compact_probe,val_compact,k,qualified=chosen
    values={'base':val_s,'score_boundary':prior_adjusted_score(val_score,prior,val_s,threshold.threshold),
            'full_hidden_boundary':prior_adjusted_score(val_full,prior,val_s,threshold.threshold),
            'compact_boundary':prior_adjusted_score(val_compact,prior,val_s,threshold.threshold)}
    thresholds={'base_pot':{'threshold':threshold.threshold,'policy':'label_blind_POT'},
                'base_validation_threshold':choose_threshold(v_y,val_s)}
    thresholds.update({key:choose_threshold(v_y,value) for key,value in values.items() if key!='base'})
    save_scores(out/'validation_evidence.npz',y=np.asarray(v_y),groups=np.asarray(data.full(inputs,'validation',groups=True)),
                        correctness=c_val,full_logits=val_full,score_logits=val_score,compact_logits=val_compact,**values)
    np.savez_compressed(out/'boundary_fit_evidence.npz',index=boundary['index'],groups=boundary['groups'],
                        reference_label=boundary['y'],base_scores=s_fit,correctness=c_fit)
    for role,model,d in [('score_probe',score_probe,dimensions),('full_probe',full_probe,dimensions),('compact_probe',compact_probe,k)]:
        save_probe(out/f'{role}.pt',model,layers,d)
    recipe={'dataset':name,'seed':seed,'backbone':bone,'base_steps':base_steps,'cnn_steps':cnn_steps,'kan_steps':kan_steps,
            'prior_correctness':prior,'base_training_label_access':False,'pot_label_access':False,
            'boundary_labels_used':True,'base_losses':detector.losses,'score_probe_losses':score_losses,
            'full_probe_losses':full_losses,'pot':threshold.to_dict(),'thresholds':thresholds,
            'validation_score_correctness':probe_metrics(c_val,val_score),'validation_full_correctness':full_stats,
            'k_candidates':candidates,'selected_k':k,'near_full_qualified':qualified,
            'score_only_within_full_tolerance':full_stats['balanced_accuracy'] is not None and probe_metrics(c_val,val_score)['balanced_accuracy'] is not None and probe_metrics(c_val,val_score)['balanced_accuracy']>=full_stats['balanced_accuracy']-.01,
            'selected_dimensions':rank[:k].tolist(),'dimension_importance':importance.tolist(),
            'definition':'Ranked predictive coordinates conditional on score context; not causally verified knobs.',
            'fit_seconds':time.monotonic()-started,'input_manifest_sha256':file_hash(inputs/'manifest.json')}
    recipe['checkpoint_hashes']={p.name:file_hash(p) for p in out.iterdir() if p.suffix in ('.pt','.npz')}
    save_json(out/'recipe.json',recipe)
    print(f'fit {name} {bone} s{seed} k={k} near_full={qualified} complete',flush=True)
    del h_fit,val_h,validation,v_y,boundary;gc.collect()
    return Fitted(detector,prep,hnorm,anorm,score_probe,full_probe,compact_probe,recipe,out)


def predict_test(fitted,inputs,device,batch_size):
    x=data.full(inputs,'test');r=fitted.recipe;rank=r['selected_dimensions'];t=r['pot']['threshold']
    names=('base','compact_boundary') if r['backbone']=='random' else ('base','score_boundary','full_hidden_boundary','compact_boundary')
    output={n:np.empty(len(x),np.float64) for n in names}
    raw_logits={n:np.empty(len(x),np.float32) for n in names if n!='base'}
    for start in range(0,len(x),batch_size):
        end=min(start+batch_size,len(x));s,h=extract_state(fitted.detector,fitted.prep,x[start:end],device)
        hh=fitted.hidden_norm.transform(h);aa=fitted.aux_norm.transform(score_features(s,t));output['base'][start:end]=s
        probes={'compact_boundary':(fitted.compact_probe,hh[:,:,rank])}
        if r['backbone']=='kronos':probes.update(score_boundary=(fitted.score_probe,None),full_hidden_boundary=(fitted.full_probe,hh))
        for name,(probe,states) in probes.items():
            logits=predict_logits(probe,states,aa,device,batch_size)
            raw_logits[name][start:end]=logits
            output[name][start:end]=prior_adjusted_score(logits,r['prior_correctness'],s,t)
    path=fitted.path/'test_scores.npz'
    save_prediction_scores(path,output['base'],raw_logits,r['prior_correctness'],t,output)
    return path


def evaluate_saved(fitted,labels,groups):
    r=fitted.recipe;records=[]
    with load_scores(fitted.path/'test_scores.npz') as saved:
        names=['base_pot','compact_boundary'] if r['backbone']=='random' else ['base_pot','base_validation_threshold','score_boundary','full_hidden_boundary','compact_boundary']
        for name in names:
            score=saved['base' if name.startswith('base_') else name]
            threshold=r['thresholds'][name]
            record={'dataset':r['dataset'],'seed':r['seed'],'backbone':r['backbone'],'method':name,
                    'metrics':evaluate(labels,score,threshold_value(threshold)),'operating_point':threshold,
                    'selected_k':r['selected_k'] if name=='compact_boundary' else None,
                    'test_scores_sha256':file_hash(fitted.path/'test_scores.npz'),
                    'recipe_sha256':file_hash(fitted.path/'recipe.json')}
            records.append(record)
    save_json(fitted.path/'metrics.json',records)
    return records


def load_fitted(path,weight_path,device):
    path=Path(path);r=json.loads((path/'recipe.json').read_text())
    prep=Preprocessor()
    with np.load(path/'preprocessing.npz',allow_pickle=False) as f:
        for name in f.files:setattr(prep,name,f[name])
    dimensions=int(prep.keep.sum()+prep.missing.sum())
    detector=AdapterDetector(weight_path,r['seed'],r['backbone']=='random',device,r['base_steps'])
    detector.model=make_adapter(dimensions,weight_path,r['seed'],r['backbone']=='random').to(device)
    if r['backbone']=='random':detector.model.backbone.load_state_dict(torch.load(path/'random_backbone.pt',map_location=device,weights_only=True))
    checkpoint=torch.load(path/'adapter.pt',map_location=device,weights_only=True)
    detector.model.encoder.load_state_dict(checkpoint['encoder']);detector.model.decoder.load_state_dict(checkpoint['decoder']);detector.model.eval()
    return Fitted(detector,prep,Standardizer.load(path/'hidden_normalization.npz'),Standardizer.load(path/'score_normalization.npz'),
                  load_probe(path/'score_probe.pt',device),load_probe(path/'full_probe.pt',device),load_probe(path/'compact_probe.pt',device),r,path)


def run(args):
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();torch.set_num_threads(args.threads)
    from .core import source_commit,source_fingerprints
    runtime={'source_commit':source_commit(),'source_fingerprints':source_fingerprints(),
             'packages':{n:importlib.metadata.version(n) for n in ('torch','numpy','pandas','scipy','scikit-learn','huggingface-hub')},
             'device':args.device,'dataset':args.dataset,'seeds':list(args.seeds),'phase':getattr(args,'phase','qualification'),
             'weight_revision':WEIGHT_REVISION,'weights_sha256':WEIGHT_SHA,'paid_compute_usd':0,
             'base_unsupervised':True,'enhancement_supervised':True,'retrospective_test_reuse':True}
    save_json(output/'runtime.json',runtime)
    weight_path=weights(output/'weights'/'Kronos-mini')
    runtime['weights_sha256']=file_hash(weight_path/'model.safetensors');save_json(output/'runtime.json',runtime)
    inputs=output/'input'/args.dataset;data.prepare(args.dataset,inputs,args.data_root)
    fitted=[]
    with threadpool_limits(limits=args.threads):
        for seed in args.seeds:
            for random_backbone in (False,True):
                fitted.append(fit_one(args.dataset,seed,random_backbone,inputs,output,weight_path,args.device,args.batch_size,
                                      args.base_steps,args.cnn_steps,args.kan_steps))
        seal={'dataset':args.dataset,'all_recipes_frozen_before_test_target_access':True,
              'recipes':{str(f.path.relative_to(output)):file_hash(f.path/'recipe.json') for f in fitted},
              'source_commit':runtime['source_commit'],'test_labels_used_to_select_any_recipe':False}
        save_json(output/'test_label_gate.json',seal)
        for i,f in enumerate(fitted):
            print(f'predict {i+1}/{len(fitted)} {args.dataset} {f.recipe["backbone"]} s{f.recipe["seed"]}',flush=True)
            predict_test(f,inputs,args.device,args.batch_size)
        # FIRST test-label access by experiment fitting/selection code, after all recipes and predictions.
        labels=data.full(inputs,'test',targets=True);groups=data.full(inputs,'test',groups=True)
        np.savez_compressed(output/'test_reference.npz',y=np.asarray(labels),groups=np.asarray(groups))
        np.savez_compressed(output/'audit_test_features.npz',X=np.asarray(data.full(inputs,'test')[:128]),row=np.arange(min(128,len(labels))))
        records=[]
        for f in fitted:records.extend(evaluate_saved(f,labels,groups))
    save_json(output/'records.json',records)
    shutil.copy2(inputs/'manifest.json',output/'input_manifest.json')
    # Preserve cohort identities, not a second multi-GB copy of public source features.
    (output/'cohort_indices').mkdir(exist_ok=True)
    for f in inputs.glob('*.npz'):
        with np.load(f,allow_pickle=False) as s:
            payload={n:s[n] for n in s.files if n!='X'}
        np.savez_compressed(output/'cohort_indices'/f.name,**payload)
    if not args.keep_inputs:
        shutil.rmtree(output/'input')
    save_json(output/'complete.json',{'status':'complete','dataset':args.dataset,'phase':runtime['phase'],'backbone_fits':len(fitted),
              'method_records':len(records),'test_rows':len(labels),'total_seconds':time.monotonic()-started,
              'gate_sha256':file_hash(output/'test_label_gate.json'),'all_test_labels_post_seal':True,
              'all_records':str((output/'records.json').name)})
    print('complete '+args.dataset+' '+str(len(records))+' records',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=data.DATASETS,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=data.DEFAULT_ROOT)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=data.SEEDS)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--base-steps',type=int,default=400);p.add_argument('--cnn-steps',type=int,default=250);p.add_argument('--kan-steps',type=int,default=150)
    p.add_argument('--keep-inputs',action='store_true')
    p.add_argument('--phase',choices=['qualification','benchmark'],default='benchmark')
    args=p.parse_args()
    if any(v<1 for v in (args.threads,args.batch_size,args.base_steps,args.cnn_steps,args.kan_steps)):p.error('Positive compute settings required')
    run(args)


if __name__=='__main__':main()
