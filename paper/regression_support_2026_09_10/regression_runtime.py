"""Regression-bin adapter for the unchanged pinned TabDPT latent runtime."""
from __future__ import annotations
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from encoded_selection_revision import load_pinned_runtime
HERE = Path(__file__).resolve().parent
BASE = ROOT / 'results/review_revision/regression_support'
ARMS = ['original', 'enrich01_sameinit', 'enrich05_sameinit', 'enrich05_quantileinit']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ah(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.dtype.str, value.shape)).encode() + value.tobytes()).hexdigest()


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); os.replace(tmp, path)


def save(path, **values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    assert all(np.asarray(v).dtype.kind != 'O' for v in values.values())
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **values); os.replace(tmp, path)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: v.copy() for k, v in z.items()}


def checkpoint():
    return json.loads((ROOT / 'results/review_revision/encoded_selection/primary/protocol.json').read_text())['checkpoint']


def bin_indices(y, count=2048, low=-10., high=10.):
    """Explicit clipping diagnostic; evaluation targets remain unclipped."""
    y = np.asarray(y, dtype=np.float64)
    assert np.isfinite(y).all() and high > low and count > 0
    scaled = (np.clip(y, low, high) - low) * (count / (high - low))
    return np.clip(np.floor(scaled).astype(np.int64), 0, count - 1)


def point_metrics(lp, raw_y, mu, scale):
    lp = np.asarray(lp, np.float64); y = np.asarray(raw_y, np.float64)
    assert lp.shape == (len(y), 2048) and np.isfinite(lp).all()
    prob = np.exp(lp)
    assert np.max(np.abs(prob.sum(1) - 1)) < 2e-5
    centers = -10. + (np.arange(2048) + .5) * (20. / 2048)
    pred = prob @ centers * scale + mu
    error = pred - y; sst = np.square(y - y.mean()).sum()
    standardized = (y - mu) / scale
    return {'r2': float(1 - np.square(error).sum() / sst) if sst > 0 else None,
            'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.square(error).mean())),
            'calibration_normalized_mae': float(np.abs(error).mean() / scale),
            'calibration_normalized_rmse': float(np.sqrt(np.square(error).mean()) / scale),
            'bin_nll': float(-lp[np.arange(len(y)), bin_indices(standardized)].mean()),
            'boundary_bin_mass': float((prob[:, 0] + prob[:, -1]).mean()),
            'target_below_bins': int(np.sum(standardized < -10)),
            'target_above_bins': int(np.sum(standardized > 10)),
            'prediction_min': float(pred.min()), 'prediction_max': float(pred.max())}


class RegressionRuntime:
    def __init__(self):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        cp = checkpoint()
        self.latent = load_pinned_runtime(ROOT / cp['path'], cp['sha256'])
        self.model = self.latent.model
        self.device = self.latent.device
        self.n_think = self.latent.n_think
        self.count = int(self.model.regression_bin_count)
        self.low = float(self.model.regression_bin_min)
        self.high = float(self.model.regression_bin_max)
        assert (self.count, self.low, self.high, self.model.n_out) == (2048, -10., 10., 16)
        assert self.latent.max_features == 128 and self.model.clip_sigma == 8.
        self.centers = torch.linspace(self.low, self.high, self.count + 1, device=self.device, dtype=torch.float32)
        self.centers = (self.centers[:-1] + self.centers[1:]) * .5

    def encode(self, features):
        if not torch.is_tensor(features):
            features = torch.from_numpy(features).to(self.device)
        return self.latent.encode_rows(features)

    def logits_once(self, ctx, labels, query):
        assert labels.dtype == torch.float32 and labels.ndim == 1 and len(ctx) == len(labels)
        m = self.model; n = len(ctx); pos = n + self.n_think
        src = torch.cat([m.thinking_embed.unsqueeze(1), ctx.unsqueeze(1), query.unsqueeze(1)], 0)
        y = labels.view(n, 1, 1)
        for i, layer in enumerate(m.transformer_encoder):
            emb = m.y_encoders[i](y)
            emb = torch.cat([emb.new_zeros(self.n_think, 1, emb.shape[-1]), emb], 0)
            src = src + layer(src, emb, pos)
        return m.head(src[pos:].float()).squeeze(1)[:, m.n_out:].float()

    def forward(self, ctx, labels, query, *, precision='fp32', chunk=1024, enable_grad=False, logits=False):
        assert precision in ('fp32', 'bf16_flash') and chunk > 0 and len(query) > 0
        result = []
        with nullcontext() if enable_grad else torch.no_grad():
            for start in range(0, len(query), chunk):
                with (torch.autocast(device_type='cuda', dtype=torch.bfloat16) if precision == 'bf16_flash' else nullcontext()):
                    with (sdpa_kernel(SDPBackend.FLASH_ATTENTION) if precision == 'bf16_flash' else sdpa_kernel(SDPBackend.MATH)):
                        value = self.logits_once(ctx, labels, query[start:start + chunk])
                result.append(value if logits else torch.log_softmax(value.float(), -1))
        return torch.cat(result)

    def expectation(self, lp):
        return (lp.exp() * self.centers).sum(-1)

    def teacher(self, pool, labels, seed):
        halves = np.array_split(np.random.default_rng(seed + 1234).permutation(len(labels)), 2)
        result = torch.empty(len(labels), self.count, device=self.device)
        for i, query in enumerate(halves):
            ctx = torch.as_tensor(halves[1 - i], device=self.device)
            q = torch.as_tensor(query, device=self.device)
            result[q] = self.forward(pool[ctx], labels[ctx], pool[q])
        assert torch.isfinite(result).all()
        return result, halves
