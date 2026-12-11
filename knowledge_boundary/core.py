"""Correctness probes, compact spline boundaries and frozen score correction."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import balanced_accuracy_score, average_precision_score, precision_recall_curve
import torch
from torch import nn


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(2**20): h.update(block)
    return h.hexdigest()


def source_commit(root=None):
    """CQ Kaggle transports a pinned archive without .git; require its SHA."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    declared = os.environ.get('KB_SOURCE_COMMIT')
    if declared is not None and re.fullmatch(r'[0-9a-f]{40}', declared) is None:
        raise ValueError('KB_SOURCE_COMMIT must be a full lowercase commit SHA')
    if (root/'.git').exists():
        actual = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        if declared is not None and declared != actual:
            raise ValueError('Declared CQ commit differs from checkout HEAD')
        return actual
    if declared is None:
        raise ValueError('Source archive requires CQ-pinned KB_SOURCE_COMMIT')
    return declared


def source_fingerprints():
    root=Path(__file__).resolve().parents[1]
    paths=[*sorted((root/'knowledge_boundary').glob('*.py')),root/'benchmarks/models.py',
           root/'benchmarks/data.py',root/'requirements-knowledge-boundary.txt',root/'scripts/run_boundary_cq.sh']
    return {str(p.relative_to(root)):file_hash(p) for p in paths}


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def correctness(labels, scores, threshold):
    y, s = np.asarray(labels), np.asarray(scores)
    if y.ndim != 1 or y.shape != s.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('Correctness requires original binary reference labels')
    return ((s >= threshold) == y).astype(np.int8)


def prior_adjusted_score(logits, correct_prior, base_scores, base_threshold):
    """Ranking score, not a guarantee of calibrated anomaly posterior.

    Balanced probe sampling has class prior .5. Restore the observed fitting
    prior in log-odds before mapping correctness to the reference-label score.
    No ground-truth argument is accepted at inference time.
    """
    p = expit(np.asarray(logits, dtype=np.float64) + logit(np.clip(correct_prior, 1e-6, 1-1e-6)))
    base_alarm = np.asarray(base_scores) >= base_threshold
    return np.where(base_alarm, p, 1-p)


def choose_threshold(labels, scores):
    """Validation-only exact F1 search; prefer fewer alarms on ties."""
    y, s = np.asarray(labels), np.asarray(scores)
    if y.ndim != 1 or y.shape != s.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError('Invalid validation scores or reference labels')
    if not y.sum():
        return {'threshold': None, 'policy': 'no_positive_validation_no_alarm', 'validation_f1': 0.}
    p, r, thresholds = precision_recall_curve(y, s)
    f = np.divide(2*p[:-1]*r[:-1], p[:-1]+r[:-1], out=np.zeros_like(p[:-1]), where=(p[:-1]+r[:-1]) > 0)
    selected = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12, rtol=0))[-1]
    return {'threshold': float(thresholds[selected]), 'policy': 'validation_max_f1_largest_threshold_tie',
            'validation_f1': float(f[selected])}


def threshold_value(record):
    return np.inf if record['threshold'] is None else float(record['threshold'])


def probe_metrics(c, logits):
    c, logits = np.asarray(c), np.asarray(logits)
    both = len(np.unique(c)) == 2
    return {'balanced_accuracy': float(balanced_accuracy_score(c, logits >= 0)) if both else None,
            'error_average_precision': float(average_precision_score(1-c, -logits)) if both else None,
            'correct': int(c.sum()), 'errors': int((c == 0).sum()),
            'note': 'Balanced-logit threshold0 for compactness; error AP uses incorrect decisions as positive.'}


class Standardizer:
    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.center = x.mean(0).astype(np.float32)
        self.scale = np.where(x.std(0) > 1e-6, x.std(0), 1.).astype(np.float32)
        return self

    def transform(self, x):
        return np.clip((np.asarray(x, dtype=np.float32)-self.center)/self.scale, -8, 8).astype(np.float32)

    def save(self, path): np.savez(path, center=self.center, scale=self.scale)

    @classmethod
    def load(cls, path):
        obj=cls()
        with np.load(path,allow_pickle=False) as f: obj.center,obj.scale=f['center'],f['scale']
        return obj


def score_features(scores, threshold):
    r = np.log(np.maximum(np.asarray(scores, dtype=np.float64), 1e-12))-np.log(max(threshold, 1e-12))
    return np.column_stack([r, np.abs(r), np.asarray(scores) >= threshold]).astype(np.float32)


class ScoreProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.score_head = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, h, aux): return self.score_head(aux).squeeze(-1)


class CNNProbe(ScoreProbe):
    """Small-depth adaptation of the paper's three-view analysis probe."""
    def __init__(self, layers, dimensions):
        super().__init__()
        self.norm = nn.LayerNorm(dimensions)
        self.branches = nn.ModuleList([nn.Conv2d(1, 8, k, padding=(k[0]//2, k[1]//2))
                                       for k in ((3, 1), (1, 9), (3, 3))])
        self.hidden_head = nn.Linear(24, 1)

    def maps(self, h):
        return [torch.relu(branch(self.norm(h).unsqueeze(1))) for branch in self.branches]

    def forward(self, h, aux):
        features = torch.cat([m.amax(dim=(2, 3)) for m in self.maps(h)], dim=1)
        return self.hidden_head(features).squeeze(-1)+super().forward(h, aux)


def cubic_basis(x, knots):
    """Cox-de Boor degree3 basis, clamped endpoints; differentiable inside cells."""
    x = x.clamp(float(knots[0]), float(knots[-1])-1e-6).unsqueeze(-1)
    basis = ((x >= knots[:-1]) & (x < knots[1:])).to(x.dtype)
    for degree in (1, 2, 3):
        n = len(knots)-degree-1
        da = knots[degree:degree+n]-knots[:n]
        db = knots[degree+1:degree+1+n]-knots[1:1+n]
        left = (x-knots[:n])/torch.where(da > 0, da, torch.ones_like(da))*basis[..., :n]
        right = (knots[degree+1:degree+1+n]-x)/torch.where(db > 0, db, torch.ones_like(db))*basis[..., 1:n+1]
        basis = left*(da > 0)+right*(db > 0)
    return basis


class SplineKANProbe(ScoreProbe):
    """Layer pooling + single-layer additive cubic-spline KAN + shared score head.

    A transparent adaptation, not the original paper's two-hidden-node KAN or
    its log-symbolic-regression expression. Coordinates are predictive candidates,
    not causally established knobs. Common score features are retained explicitly.
    """
    def __init__(self, layers, dimensions):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(layers))
        self.coefficients = nn.Parameter(torch.zeros(dimensions, 8))
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer('knots', torch.tensor([-8.]*4+[-4.8, -1.6, 1.6, 4.8]+[8.]*4))

    def forward(self, h, aux):
        pooled = (torch.softmax(self.layer_logits, 0)[None, :, None]*h).sum(1)
        value = (cubic_basis(pooled, self.knots)*self.coefficients).sum((1, 2))+self.bias
        return value+super().forward(h, aux)


class ConstantProbe(ScoreProbe):
    def __init__(self, value):
        super().__init__(); self.value = float(value)
    def forward(self, h, aux): return aux.new_full((len(aux),), self.value)


def fit_probe(model, h, aux, c, seed, steps, device):
    """Only mechanism-fitting correctness labels; no validation/test access."""
    c = np.asarray(c)
    classes = [np.flatnonzero(c == i) for i in (0, 1)]
    if any(not len(x) for x in classes):
        constant = ConstantProbe(20. if c.mean() == 1 else -20.).to(device)
        return constant, [{'step': 0, 'status': 'one_class_correctness_no_learnable_boundary'}]
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed); losses = []
    for step in range(steps):
        idx = np.concatenate([rng.choice(a, 64, replace=True) for a in classes]); rng.shuffle(idx)
        hidden = None if h is None else torch.as_tensor(h[idx], device=device)
        a = torch.as_tensor(aux[idx], device=device)
        y = torch.as_tensor(c[idx], device=device, dtype=torch.float32)
        loss = nn.functional.binary_cross_entropy_with_logits(model(hidden, a), y)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        if step % 100 == 0 or step == steps-1:
            losses.append({'step': step+1, 'loss': float(loss.detach().cpu())})
    return model.eval(), losses


def predict_logits(model, h, aux, device, batch_size=2048):
    values = []
    with torch.inference_mode():
        for start in range(0, len(aux), batch_size):
            hh = None if h is None else torch.as_tensor(h[start:start+batch_size], device=device)
            aa = torch.as_tensor(aux[start:start+batch_size], device=device)
            values.append(model(hh, aa).cpu().numpy())
    return np.concatenate(values).astype(np.float32)


def hidden_importance(model, h, c, device, seed):
    """Paper-style class-conditional map differences, fitting data only."""
    if not isinstance(model, CNNProbe): return np.zeros(h.shape[-1], dtype=np.float64)
    rng = np.random.default_rng(seed); means = []
    with torch.inference_mode():
        for label in (0, 1):
            rows = np.flatnonzero(np.asarray(c) == label)
            if not len(rows): return np.zeros(h.shape[-1], dtype=np.float64)
            rows = rng.choice(rows, min(len(rows), 4096), replace=False)
            total, count = None, 0
            for start in range(0, len(rows), 256):
                a = torch.as_tensor(h[rows[start:start+256]], device=device)
                maps = torch.stack([m.mean(1) for m in model.maps(a)]).mean(0).sum(0).cpu().numpy()
                total = maps if total is None else total+maps
                count += len(a)
            means.append(total/count)
    return np.abs(means[1]-means[0]).sum(0)


def extract_state(detector, prep, x, device):
    """Return unchanged base reconstruction scores plus the real block outputs."""
    z = prep.transform(x)
    with torch.inference_mode():
        hidden = detector.model.encoder(torch.as_tensor(z, device=device).clamp(-8, 8)).unsqueeze(1)
        layers = []
        for block in detector.model.backbone.transformer:
            hidden = block(hidden); layers.append(hidden[:, 0].cpu().numpy())
        predicted = detector.model.decoder(detector.model.backbone.norm(hidden)[:, 0]).cpu().numpy()
    scores = ((z.astype(np.float64)-predicted)**2).mean(1)
    return scores, np.stack(layers, axis=1).astype(np.float32)
