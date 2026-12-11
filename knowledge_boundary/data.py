"""Group/time-disjoint mechanism cohorts with unchanged full historical tests.

Only base/POT/fit samples are materialized, rather than all 18.9M TabFormer
training vectors. Sampling positions are chosen without labels. Test and
validation are streamed in source order and retain natural class prevalence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.data import point_features, hash_onehot, signed_log
from scripts.data.load_supervised_data import load_sapienza, load_sd_fmm
from scripts.data.prepare_supervised_data import DEFAULT_ROOT, FEATURES
from scripts.data.transaction_data import iter_table, map_labels, asset_info, open_asset, stream_digest
from .core import save_json, file_hash

DATASETS = ('sapienza_15S', 'sd_stock', 'sd_crypto', 'tabformer')
SEEDS = (42, 43, 44)


def group_id(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8], 'little') & ((1 << 63)-1)


def group_roles(groups):
    """Whole groups; all folds fixed by ID alone, independent of seeds/labels."""
    unique = sorted(np.unique(groups).tolist(), key=lambda v: hashlib.sha256(f'kb-v1:{v}'.encode()).hexdigest())
    if len(unique) < 5: raise ValueError('Need at least five calibration groups')
    n_pot = max(2, round(.25*len(unique)))
    n_fit = min(len(unique)-n_pot-1, len(unique)//2)
    mapping = {v: ('pot' if i < n_pot else 'boundary_fit' if i < n_pot+n_fit else 'validation')
               for i, v in enumerate(unique)}
    return np.array([mapping[int(v)] for v in groups])


def sample_indices(n, cap, seed):
    return np.sort(np.random.default_rng(seed).choice(n, min(n, cap), replace=False))


def write_sample(root, role, seed, x, groups, y=None):
    cap = 100000 if role == 'pot' else 50000
    offset = {'base_train': 0, 'pot': 100, 'boundary_fit': 1000}[role]
    index = sample_indices(len(x), cap, seed+offset)
    payload = {'X': np.asarray(x[index], dtype=np.float32), 'index': index, 'groups': groups[index]}
    if role == 'boundary_fit': payload['y'] = np.asarray(y[index], dtype=np.int8)
    path = root / f'{role}_{seed}.npz'; np.savez_compressed(path, **payload)
    return {'rows': len(index), 'index_sha256': hashlib.sha256(index.tobytes()).hexdigest(), 'file_sha256': file_hash(path)}


def write_full(root, role, x, y, groups):
    np.asarray(x, dtype=np.float32).tofile(root/f'{role}.x.f32')
    np.asarray(y, dtype=np.int8).tofile(root/f'{role}.y.i8')
    np.asarray(groups, dtype=np.int64).tofile(root/f'{role}.groups.i64')
    return {'rows': len(x), 'groups': len(np.unique(groups)), 'positives': int(np.sum(y))}


def prepare_market(name, root, data_root):
    is_sapienza = name == 'sapienza_15S'
    cohorts = []
    for split in ('train', 'validation', 'test'):
        if is_sapienza:
            x, y, metadata = load_sapienza('15S', split, data_root)
            groups = np.array([group_id('coin:'+v) for v in metadata.symbol], dtype=np.int64)
            features = FEATURES
        else:
            market = 'stock' if name == 'sd_stock' else 'crypto'
            x, y, indices = load_sd_fmm(market, split, data_root)
            x, features = point_features(x); y = y.reshape(-1)
            groups = np.repeat([group_id(f'{name}:sequence:{v}') for v in indices], 160).astype(np.int64)
        cohorts.append((x, y, groups))
    train, cal, test = cohorts
    roles = group_roles(cal[2]); meta = {'dataset': name, 'features': list(features), 'feature_count': train[0].shape[1],
                                        'base_train_source_rows': len(train[0]), 'samples': {},
                                        'split_policy': 'Existing outer partitions; original calibration groups split 25/50/remainder into POT/fit/validation; minimum2/2/1 for five groups.'}
    role_groups = {}
    for role in ('pot', 'boundary_fit', 'validation'):
        mask = roles == role; x, y, groups = cal[0][mask], cal[1][mask], cal[2][mask]
        role_groups[role] = sorted(np.unique(groups).tolist())
        if role == 'validation': meta[role] = write_full(root, role, x, y, groups)
        else:
            for seed in SEEDS: meta['samples'][f'{role}_{seed}'] = write_sample(root, role, seed, x, groups, y)
    for seed in SEEDS: meta['samples'][f'base_train_{seed}'] = write_sample(root, 'base_train', seed, train[0], train[2])
    meta['test'] = write_full(root, 'test', *test)
    role_groups['base_train'] = sorted(np.unique(train[2]).tolist()); role_groups['test'] = sorted(np.unique(test[2]).tolist())
    assert all(not set(a) & set(b) for i,a in enumerate(role_groups.values()) for b in list(role_groups.values())[i+1:])
    meta['group_partition_sha256'] = hashlib.sha256(json.dumps(role_groups,sort_keys=True).encode()).hexdigest()
    meta['group_partition'] = role_groups
    return meta


def tab_roles(d):
    year, month = np.asarray(d.Year), np.asarray(d.Month)
    return np.where(year <= 2016, 'base_train', np.where(year >= 2018, 'test',
                    np.where(month <= 3, 'pot', np.where(month <= 9, 'boundary_fit', 'validation'))))


def tab_features(d):
    minute = pd.to_timedelta(d.Time.astype(str)+':00').dt.total_seconds().to_numpy()/60
    amount = pd.to_numeric(d.Amount.astype(str).str.replace('$','',regex=False), errors='raise')
    x = np.column_stack([signed_log(amount), d.Month, d.Day, np.sin(minute*2*np.pi/1440),
                         np.cos(minute*2*np.pi/1440), d['Errors?'].notna(), d['Merchant State'].isna(),
                         d.Zip.isna(), hash_onehot(d['Use Chip'],8), hash_onehot(d.MCC,32)])
    return x.astype(np.float32)


def prepare_tabformer(root, transaction_root):
    options = {} if transaction_root is None else {'root': transaction_root}
    # Hash the actual publisher archive, not just a filename or URL.
    info = asset_info('tabformer', **options)
    with open_asset('tabformer', **options) as f: size, sha = stream_digest(f)
    if (size, sha) != (info['bytes'], info['sha256']): raise ValueError('TabFormer publisher archive mismatch')
    counts = dict.fromkeys(('base_train','pot','boundary_fit','validation','test'), 0)
    for d in iter_table('tabformer', chunksize=200000, usecols=['Year','Month'], **options):
        roles = tab_roles(d)
        for role in counts: counts[role] += int(np.count_nonzero(roles == role))
    print('prepare TabFormer time-only counts 1/2 '+json.dumps(counts), flush=True)
    arrays, sampled = {}, {}
    for role, n in counts.items():
        if not n: raise ValueError(f'Empty TabFormer {role}')
        if role in ('test','validation'):
            arrays[role] = [np.memmap(root/f'{role}.{ext}', mode='w+', dtype=dtype, shape=shape)
                            for ext,dtype,shape in [('x.f32','float32',(n,48)),('y.i8','int8',(n,)),('groups.i64','int64',(n,))]]
        else:
            cap = 100000 if role == 'pot' else 50000
            offset = {'base_train':0,'pot':100,'boundary_fit':1000}[role]
            for seed in SEEDS:
                idx = sample_indices(n,cap,seed+offset)
                sampled[role,seed] = {'index':idx,'X':np.empty((len(idx),48),np.float32),
                                      'groups':np.empty(len(idx),np.int64),'y':np.empty(len(idx),np.int8)}
    position = dict.fromkeys(counts,0)
    usecols=['Year','Month','Day','Time','Amount','Use Chip','Merchant State','Zip','MCC','Errors?','User','Is Fraud?']
    for d in iter_table('tabformer', chunksize=100000, usecols=usecols, low_memory=False, **options):
        roles=tab_roles(d); x=tab_features(d); y=map_labels('tabformer',d['Is Fraud?'])
        mapping={v:group_id('user:'+str(v)) for v in d.User.unique()}
        groups=d.User.map(mapping).to_numpy(dtype=np.int64)
        for role in counts:
            mask=roles==role; n=int(mask.sum())
            if not n: continue
            begin,end=position[role],position[role]+n
            xx,yy,gg=x[mask],y[mask],groups[mask]
            if role in arrays:
                for target,value in zip(arrays[role],(xx,yy,gg)): target[begin:end]=value
            else:
                for seed in SEEDS:
                    s=sampled[role,seed]; lo,hi=np.searchsorted(s['index'],[begin,end])
                    loc=s['index'][lo:hi]-begin
                    s['X'][lo:hi]=xx[loc];s['y'][lo:hi]=yy[loc];s['groups'][lo:hi]=gg[loc]
            position[role]=end
    assert position==counts and sum(counts.values())==24386900
    meta={'dataset':'tabformer','feature_count':48,'features':['log_amount','month','day','minute_sin','minute_cos','errors_present','state_missing','zip_missing']+[f'chip_hash_{i}' for i in range(8)]+[f'mcc_hash_{i}' for i in range(32)],
          'base_train_source_rows':counts['base_train'],'source_archive_sha256':sha,'source_counts':counts,'samples':{},
          'split_policy':'Year<=2016 base; 2017 Jan-Mar POT, Apr-Sep boundary-fit, Oct-Dec validation; Year>=2018 full test. Users may recur across time; test uncertainty clustered by User.'}
    for (role,seed),s in sampled.items():
        if role!='boundary_fit': s.pop('y')
        path=root/f'{role}_{seed}.npz'; np.savez_compressed(path,**s)
        meta['samples'][f'{role}_{seed}']={'rows':len(s['index']),'index_sha256':hashlib.sha256(s['index'].tobytes()).hexdigest(),'file_sha256':file_hash(path)}
    for role, a in arrays.items():
        for v in a: v.flush()
        meta[role]={'rows':counts[role],'groups':len(np.unique(a[2])),'positives':int(a[1].sum())}
    return meta


def prepare(name, root, data_root=DEFAULT_ROOT):
    root=Path(root); root.mkdir(parents=True,exist_ok=False)
    meta=prepare_tabformer(root,Path(data_root)/'transactions') if name=='tabformer' else prepare_market(name,root,data_root)
    meta['files']={p.name:{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in sorted(root.iterdir()) if p.is_file()}
    save_json(root/'manifest.json',meta)
    print('prepared '+name+' '+json.dumps({k:meta[k] for k in ('validation','test')}),flush=True)
    return meta


def sample(root,role,seed):
    with np.load(Path(root)/f'{role}_{seed}.npz',allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def full(root,role,targets=False,groups=False):
    root=Path(root); meta=json.loads((root/'manifest.json').read_text()); n=meta[role]['rows']
    if targets: return np.memmap(root/f'{role}.y.i8',mode='r',dtype='int8',shape=(n,))
    if groups: return np.memmap(root/f'{role}.groups.i64',mode='r',dtype='int64',shape=(n,))
    return np.memmap(root/f'{role}.x.f32',mode='r',dtype='float32',shape=(n,meta['feature_count']))
