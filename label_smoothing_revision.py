"""Training-only, confidence-matched uniform label smoothing.

No example-specific teacher prediction reaches the control optimizer. The
teacher contributes one scalar: its mean probability on the correct label.
Historical compile functions receive a synthetic distribution and retain their
exact CE+KL optimizer implementation. Its gradient equals 2*smoothed CE.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def confidence_matched_targets(teacher_probabilities, labels):
    q = np.asarray(teacher_probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if q.ndim != 2 or len(q) != len(y) or q.shape[1] < 2:
        raise ValueError("Expected aligned multiclass probabilities and labels")
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("Teacher probabilities must be finite and nonnegative")
    np.testing.assert_allclose(q.sum(1), 1., atol=2e-5, rtol=2e-5)
    if y.min() < 0 or y.max() >= q.shape[1]:
        raise ValueError("Labels and teacher columns do not agree")
    classes = q.shape[1]
    correct_mass = float(q[np.arange(len(y)), y].mean())
    alpha = .5 * (1. - correct_mass) / (1. - 1. / classes)
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid implied smoothing coefficient")
    replacement = np.full(q.shape, (1. - correct_mass)/(classes - 1), np.float64)
    replacement[np.arange(len(y)), y] = correct_mass
    onehot = np.eye(classes)[y]
    effective = .5 * (onehot + replacement)
    conventional = (1. - alpha) * onehot + alpha / classes
    np.testing.assert_allclose(effective, conventional, atol=1e-12, rtol=0)
    np.testing.assert_allclose(effective[np.arange(len(y)), y].mean(),
                               .5 * (1. + correct_mass), atol=1e-12, rtol=0)
    return replacement.astype(np.float32), {
        "alpha": alpha, "teacher_mean_correct_probability": correct_mass,
        "effective_mean_correct_probability": .5 * (1. + correct_mass),
        "n_train": len(y), "n_classes": classes,
        "rule": "alpha=.5*mean_train(1-q_y)/(1-1/C)",
        "objective": "2*CE((1-alpha)*onehot+alpha/C,p)",
        "implementation": "CE(onehot,p)+KL(replacement,p); same gradients, additive constant only",
        "teacher_information_retained": "one dataset-level OOF correct-label confidence scalar",
    }


def gradient_check(log_probabilities, labels, replacement, alpha, parameters):
    """Independently differentiate the original and explicit control objectives."""
    lp = log_probabilities
    y = labels.long()
    r = replacement.to(lp)
    old_form = F.nll_loss(lp, y) + F.kl_div(lp, r, reduction="batchmean")
    onehot = F.one_hot(y, lp.shape[-1]).to(lp)
    smoothed = (1. - alpha) * onehot + alpha / lp.shape[-1]
    explicit = -2. * (smoothed * lp).sum(-1).mean()
    first = torch.autograd.grad(old_form, parameters, retain_graph=True)
    second = torch.autograd.grad(explicit, parameters)
    deltas = [float((a-b).abs().max()) for a,b in zip(first, second)]
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=3e-3)
    entropy = -(r * r.clamp_min(1e-30).log()).sum(-1).mean()
    torch.testing.assert_close(explicit-old_form, entropy, atol=2e-5, rtol=2e-5)
    return {"max_gradient_difference": max(deltas),
            "gradient_norm": float(sum(g.square().sum() for g in second).sqrt()),
            "loss_constant_identity": True}
