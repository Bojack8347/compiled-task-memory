"""Frozen TabPFN v1 context optimization using TuneTables' bundled checkpoint.

The fast forward changes only ``need_weights=False`` in standard PyTorch MHA.
The original released forward remains available for numerical/gradient checks.
No checkpoint, encoder, label pathway or transformer weight is updated.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
from release_paths import tunetables_package, tunetables_checkpoint
TT_PACKAGE = tunetables_package()
DEFAULT_CHECKPOINT = tunetables_checkpoint()


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenFeatureScaler:
    """Train-fitted model input scaling, shared by every matched arm.

    This is an explicitly specified common pipeline, not a reproduction of the
    released wrapper's independently fitted train/query normalization.
    """
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(0)
        self.scale = X.std(0, ddof=1)
        self.scale = np.where(np.isfinite(self.scale) & (self.scale > 1e-8), self.scale, 1.0)
        self.n_features = X.shape[1]
        return self

    def transform(self, X):
        Z = np.clip((np.asarray(X, dtype=np.float64) - self.mean) / self.scale, -10.0, 10.0)
        return np.ascontiguousarray(Z * (100.0 / self.n_features), dtype=np.float32)


class FrozenTuneTablesRuntime:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="cuda"):
        if str(TT_PACKAGE) not in sys.path:
            sys.path.insert(0, str(TT_PACKAGE))
        # The existing local checkpoint is a trusted legacy model+config tuple.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        from tunetables.scripts.model_builder import load_model_only_inference
        self.checkpoint = Path(checkpoint).resolve()
        self.device = torch.device(device)
        with contextlib.redirect_stdout(io.StringIO()):
            loaded, self.config = load_model_only_inference(str(self.checkpoint.parent), self.checkpoint.name, str(device), 0, 2)
        self.model = loaded[2].to(self.device).eval()
        self.model.requires_grad_(False)
        self.max_features = int(self.config["num_features"])
        self.width = int(self.config["emsize"])
        assert self.model.efficient_eval_masking
        assert self.model.pos_encoder is None and self.model.style_encoder is None
        assert self.model.input_ln is None and self.model.global_att_embeddings is None
        assert not self.model.full_attention
        for layer in self.model.transformer_encoder.layers:
            layer.recompute_attn = False

    def tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def pad(self, X):
        if X.shape[-1] > self.max_features:
            raise ValueError(f"Expected <= {self.max_features} features, got {X.shape[-1]}")
        return F.pad(X, (0, self.max_features - X.shape[-1]))

    def encode(self, X):
        return self.model.encoder(self.pad(X).unsqueeze(1))[:, 0]

    @staticmethod
    def _finish_layer(layer, residual, attention):
        out = residual + layer.dropout1(attention)
        if not layer.pre_norm:
            out = layer.norm1(out)
        feed_input = layer.norm2(out) if layer.pre_norm else out
        out = out + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(feed_input)))))
        return out if layer.pre_norm else layer.norm2(out)

    def forward_tokens(self, slots, labels, queries, n_classes):
        ctx = slots.unsqueeze(1) + self.model.y_encoder(labels.float().reshape(-1, 1, 1))
        query = self.encode(queries).unsqueeze(1)
        k = len(ctx)
        state = torch.cat((ctx, query), dim=0)
        for layer in self.model.transformer_encoder.layers:
            source = layer.norm1(state) if layer.pre_norm else state
            left = layer.self_attn(source[:k], source[:k], source[:k], need_weights=False)[0]
            right = layer.self_attn(source[k:], source[:k], source[:k], need_weights=False)[0]
            state = self._finish_layer(layer, state, torch.cat((left, right), dim=0))
        return self.model.decoder(state[k:])[:, 0, :n_classes]

    def forward_features(self, context, labels, queries, n_classes):
        return self.forward_tokens(self.encode(context), labels, queries, n_classes)

    def forward_native_features(self, context, labels, queries, n_classes):
        X = self.pad(torch.cat((context, queries), dim=0)).unsqueeze(1)
        y = torch.cat((labels.float(), labels.new_zeros(len(queries)).float())).unsqueeze(1)
        return self.model((X, y), single_eval_pos=len(context))[:, 0, :n_classes]

    def forward_native_tokens(self, slots, labels, queries, n_classes):
        """Native TuneTables prefix path, with autograd linked to the argument."""
        model = self.model
        model.prefix_size = len(slots)
        model.prefix_embedding = nn.Embedding(len(slots), self.width).to(self.device)
        # Hook the native embedding parameter to preserve the input's gradient.
        model.prefix_embedding._parameters["weight"] = slots
        model.prefix_y_embedding = labels
        try:
            X = self.pad(queries).unsqueeze(1)
            y = torch.zeros((len(queries), 1), device=self.device)
            return model((X, y), single_eval_pos=0)[:, 0, :n_classes]
        finally:
            model.prefix_size = 0
            del model.prefix_embedding
            del model.prefix_y_embedding

    @torch.no_grad()
    def build_context_cache(self, context, labels):
        state = self.encode(context).unsqueeze(1) + self.model.y_encoder(labels.float().reshape(-1, 1, 1))
        cache = []
        for layer in self.model.transformer_encoder.layers:
            source = layer.norm1(state) if layer.pre_norm else state
            cache.append(source.detach())
            attention = layer.self_attn(source, source, source, need_weights=False)[0]
            state = self._finish_layer(layer, state, attention)
        return cache

    @torch.no_grad()
    def predict_cached(self, cache, queries, n_classes, batch_size=512):
        predictions = []
        for batch in queries.split(batch_size):
            state = self.encode(batch).unsqueeze(1)
            for layer, context in zip(self.model.transformer_encoder.layers, cache):
                source = layer.norm1(state) if layer.pre_norm else state
                attention = layer.self_attn(source, context, context, need_weights=False)[0]
                state = self._finish_layer(layer, state, attention)
            predictions.append(self.model.decoder(state)[:, 0, :n_classes].div(.8).softmax(-1))
        return torch.cat(predictions)

    @torch.no_grad()
    def predict(self, values, labels, queries, n_classes, space="embedding", batch_size=512):
        forward = self.forward_tokens if space == "embedding" else self.forward_features
        return torch.cat([forward(values, labels, batch, n_classes).div(.8).softmax(-1) for batch in queries.split(batch_size)])


def stratified_indices(y, budget, seed):
    """At least one row per class, exactly K rows; replacement only if K>N."""
    y = np.asarray(y)
    classes = np.unique(y)
    if budget < len(classes):
        raise ValueError("Context budget must cover all classes")
    rng = np.random.default_rng(seed)
    counts = np.array([(y == c).sum() for c in classes])
    ideal = budget * counts / counts.sum()
    allocation = np.maximum(1, np.floor(ideal).astype(int))
    while allocation.sum() > budget:
        eligible = np.flatnonzero(allocation > 1)
        allocation[eligible[np.argmax(allocation[eligible] - ideal[eligible])]] -= 1
    while allocation.sum() < budget:
        eligible = np.arange(len(classes)) if budget > len(y) else np.flatnonzero(allocation < counts)
        allocation[eligible[np.argmax(ideal[eligible] - allocation[eligible])]] += 1
    selected = np.concatenate([rng.choice(np.flatnonzero(y == c), count, replace=count > available)
                               for c, count, available in zip(classes, allocation, counts)])
    rng.shuffle(selected)
    return selected


def compile_context(runtime, X, y, teacher, initial_indices, batches, space, kl_weight, learning_rate):
    initial = X[initial_indices]
    values = (runtime.encode(initial).detach() if space == "embedding" else initial.detach()).clone().requires_grad_(True)
    labels = y[initial_indices]
    optimizer = torch.optim.Adam([values], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(len(batches), 1), eta_min=.05 * learning_rate)
    forward = runtime.forward_tokens if space == "embedding" else runtime.forward_features
    n_classes = int(y.max().item()) + 1
    losses = []
    for indices in batches:
        optimizer.zero_grad(set_to_none=True)
        logits = forward(values, labels, X[indices], n_classes)
        loss = F.cross_entropy(logits, y[indices])
        if kl_weight:
            loss = loss + kl_weight * F.kl_div(logits.log_softmax(-1), teacher[indices], reduction="batchmean")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite context optimization loss")
        loss.backward()
        if values.grad is None or not torch.isfinite(values.grad).all():
            raise FloatingPointError("Missing/non-finite context gradients")
        torch.nn.utils.clip_grad_norm_([values], 1.)
        optimizer.step()
        scheduler.step()
        if len(losses) < 1 or len(losses) == len(batches) - 1:
            losses.append(float(loss.detach()))
        else:
            losses.append(float("nan"))
    return values.detach(), labels.detach(), {"initial_loss": losses[0] if losses else None, "final_loss": losses[-1] if losses else None}
