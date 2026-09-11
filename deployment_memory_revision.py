"""Exportable TabDPT memory with KL, nested prefixes, and isolated shard leaves.

Only the root prediction context is fixed-size. Retained leaf storage and the
implemented root rebuild scale with the number of surviving shards. Deletion
means removal of a whole independent leaf conditional on fixed, nondeletable
calibration preprocessing; this is not a privacy or row-unlearning guarantee.
"""
from __future__ import annotations

import hashlib
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


def synchronize(device="cuda"):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def tensor_bytes(x):
    return x.numel() * x.element_size()


@dataclass
class CalibrationEncoder:
    """Serializable feature transform plus fixed TabDPT clip/normalization.

    Contains statistics, never the calibration rows or fitted model weights.
    The shared frozen checkpoint is an external prerequisite at serving time.
    """
    frame_transformer: object
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    first_lower: np.ndarray
    first_upper: np.ndarray
    norm_mean: np.ndarray
    norm_scale: np.ndarray
    last_lower: np.ndarray
    last_upper: np.ndarray
    max_features: int

    @classmethod
    def fit(cls, calibration_frame, runtime):
        from frame_preprocessing import fit_frame_preprocessor
        from sklearn.preprocessing import StandardScaler
        from tabdpt.utils import maskmean, maskstd

        transformer = fit_frame_preprocessor(
            calibration_frame, max_features=runtime.max_features)
        features = transformer.transform(calibration_frame)
        scaler = StandardScaler().fit(features)
        x = torch.from_numpy(scaler.transform(features).astype(np.float32))
        x = torch.nn.functional.pad(x, (0, runtime.max_features-x.shape[1]))

        def bounds(z):
            mask = ~torch.isnan(z)
            mean = maskmean(z, mask, dim=0)
            cutoff = runtime.model.clip_sigma * maskstd(z, mask, dim=0)
            mask = mask & (cutoff >= torch.abs(z-mean))
            cutoff = runtime.model.clip_sigma * maskstd(z, mask, dim=0)
            return mean-cutoff, mean+cutoff

        first_lower, first_upper = bounds(x)
        x = torch.clip(x, first_lower, first_upper)
        mask = ~torch.isnan(x)
        mean = maskmean(x, mask, dim=0)
        scale = maskstd(x, mask, dim=0) + 1e-6
        x = (x-mean)/scale
        last_lower, last_upper = bounds(x)
        return cls(transformer, scaler.mean_, scaler.scale_,
                   first_lower.numpy(), first_upper.numpy(), mean.numpy(),
                   scale.numpy(), last_lower.numpy(), last_upper.numpy(),
                   runtime.max_features)

    def normalized(self, frame):
        x = self.frame_transformer.transform(frame)
        x = ((x-self.scaler_mean)/self.scaler_scale).astype(np.float32)
        x = np.pad(x, ((0, 0), (0, self.max_features-x.shape[1])))
        x = np.clip(x, self.first_lower, self.first_upper)
        x = (x-self.norm_mean)/self.norm_scale
        x = np.clip(x, self.last_lower, self.last_upper)
        return np.ascontiguousarray(np.nan_to_num(x, nan=0., posinf=0., neginf=0.),
                                    dtype=np.float32)

    def encode(self, frame, runtime):
        with torch.no_grad():
            return runtime.encode_rows(torch.from_numpy(self.normalized(frame))
                                       .to(runtime.device))

    @property
    def state_bytes(self):
        return len(pickle.dumps(self, protocol=5))


def ordered_stratified_indices(y, k, seed):
    """One random class-aware order, so all requested prefixes are nested.

    Every present class appears once first, then the largest proportional
    deficit receives the next slot. Sampling within class is without replacement.
    """
    y = np.asarray(y, dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    candidates = [rng.permutation(np.flatnonzero(y == c)) for c in classes]
    used = np.zeros(len(classes), dtype=int)
    order = []
    for j in range(min(k, len(y))):
        eligible = used < counts
        if j < len(classes):
            c = j
        else:
            deficit = (j+1)*counts/counts.sum()-used
            c = int(np.argmax(np.where(eligible, deficit, -np.inf)))
        order.append(candidates[c][used[c]])
        used[c] += 1
    return np.asarray(order, dtype=np.int64)


@dataclass
class LeafMemory:
    leaf_id: str
    tokens: torch.Tensor
    labels: torch.Tensor
    rows_compiled: int
    compile_seed: int

    def cpu_copy(self):
        return LeafMemory(self.leaf_id, self.tokens.detach().cpu().clone(),
                          self.labels.detach().cpu().clone(), self.rows_compiled,
                          self.compile_seed)

    def fingerprint(self):
        h = hashlib.sha256(self.leaf_id.encode())
        for x in (self.tokens, self.labels):
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


def compile_leaf(runtime, encoder, raw_frame, y, *, leaf_id, seed,
                 levels=(128, 256, 512), steps=100, lr=3e-2, kl_weight=1.):
    """Full teacher + supervised KL nested compile of an independent shard.

    The two OOF teacher folds use only this shard's labels and encoded rows.
    Minibatches sample B indices with replacement, O(B) rather than randperm(N).
    Exactly K slots are initialized, repeating stratified rows if a tiny shard
    cannot supply K distinct rows. Caller records this explicit boundary.
    """
    synchronize(runtime.device)
    start = time.perf_counter()
    pool = encoder.encode(raw_frame, runtime)
    labels = torch.as_tensor(y, dtype=torch.float32, device=runtime.device)
    synchronize(runtime.device)
    encoding_seconds = time.perf_counter()-start
    n_classes = int(runtime._deployment_n_classes)
    n = len(y)
    if n < 2:
        raise ValueError("A shard requires at least two rows for OOF targets")
    rng = np.random.default_rng(seed+1234)
    perm = rng.permutation(n)
    halves = np.array_split(perm, 2)
    teacher = torch.empty(n, n_classes, device=runtime.device)
    teacher_start = time.perf_counter()
    for j, heldout in enumerate(halves):
        context = torch.as_tensor(halves[1-j], device=runtime.device)
        query = torch.as_tensor(heldout, device=runtime.device)
        teacher[query] = runtime.forward_tokens(
            pool[context], labels[context], pool[query], n_classes)
    synchronize(runtime.device)
    teacher_seconds = time.perf_counter()-teacher_start
    k = max(levels)
    initial = ordered_stratified_indices(y, min(k, n), seed)
    initial = np.resize(initial, k)
    init_t = torch.as_tensor(initial, device=runtime.device)
    slots = nn.Parameter(pool[init_t].detach().clone().float())
    slot_labels = labels[init_t].clone()
    optimizer = torch.optim.Adam([slots], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr*.05)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimize_start = time.perf_counter()
    for _ in range(steps):
        sample = torch.randint(n, (min(512, n),), generator=generator)
        sample = sample.to(runtime.device)
        k_step = levels[int(torch.randint(len(levels), (1,), generator=generator))]
        lp = runtime.forward_tokens(slots[:k_step], slot_labels[:k_step],
                                    pool[sample], n_classes, enable_grad=True)
        loss = torch.nn.functional.nll_loss(lp, labels[sample].long())
        t = teacher[sample]
        loss = loss + kl_weight*(t.exp()*(t-lp)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([slots], 1.)
        optimizer.step()
        scheduler.step()
    synchronize(runtime.device)
    optimize_seconds = time.perf_counter()-optimize_start
    leaf = LeafMemory(str(leaf_id), slots.detach(), slot_labels.detach(), n, seed)
    return leaf, {
        "encoding_seconds": encoding_seconds, "teacher_seconds": teacher_seconds,
        "optimize_seconds": optimize_seconds,
        "compile_seconds": time.perf_counter()-start,
        "unique_init_rows": min(k, n), "n_shard_rows": n,
    }


class DeploymentMemory:
    def __init__(self, encoder, n_classes, levels=(128, 256, 512), merge_seed=2027):
        self.encoder = encoder
        self.n_classes = n_classes
        self.levels = tuple(levels)
        self.merge_seed = merge_seed
        self.leaves = {}
        self.root_tokens = None
        self.root_labels = None
        self.root_lineage = []

    def rebuild(self):
        """Actual O(m K d) rebuild, included in update/delete timings."""
        if not self.leaves:
            raise ValueError("Cannot serve an empty memory")
        leaves = [self.leaves[k] for k in sorted(self.leaves)]
        if len(leaves) == 1:
            # Preserve the optimized nesting for the initial single shard.
            tokens, labels = leaves[0].tokens, leaves[0].labels
            lineage = [(leaves[0].leaf_id, j) for j in range(len(labels))]
        else:
            tokens = torch.cat([leaf.tokens for leaf in leaves])
            labels = torch.cat([leaf.labels for leaf in leaves])
            lineage = [(leaf.leaf_id, j) for leaf in leaves
                       for j in range(len(leaf.labels))]
            idx = ordered_stratified_indices(labels.detach().cpu().numpy(),
                                             max(self.levels), self.merge_seed)
            take = torch.as_tensor(idx, device=tokens.device)
            tokens, labels = tokens[take], labels[take]
            lineage = [lineage[j] for j in idx]
        self.root_tokens = tokens.detach().clone()
        self.root_labels = labels.detach().clone()
        self.root_lineage = lineage
        synchronize(tokens.device)

    def add(self, leaf):
        if leaf.leaf_id in self.leaves:
            raise ValueError(f"Duplicate leaf: {leaf.leaf_id}")
        synchronize(leaf.tokens.device)
        start = time.perf_counter()
        self.leaves[leaf.leaf_id] = leaf
        self.rebuild()
        return time.perf_counter()-start

    def delete(self, leaf_id):
        synchronize(self.root_tokens.device)
        start = time.perf_counter()
        del self.leaves[str(leaf_id)]
        self.rebuild()
        return time.perf_counter()-start

    def context(self, k):
        if k not in self.levels:
            raise ValueError(f"Untrained prefix {k}")
        return self.root_tokens[:k], self.root_labels[:k]

    def predict(self, raw_frame, runtime, k):
        tokens = self.encoder.encode(raw_frame, runtime)
        return runtime.forward_tokens(*self.context(k), tokens, self.n_classes)

    def state_accounting(self):
        leaf_bytes = sum(tensor_bytes(l.tokens)+tensor_bytes(l.labels)
                         for l in self.leaves.values())
        root_bytes = tensor_bytes(self.root_tokens)+tensor_bytes(self.root_labels)
        return {"leaf_tensor_bytes": leaf_bytes, "root_tensor_bytes": root_bytes,
                "preprocessing_bytes": self.encoder.state_bytes,
                "retained_tensor_and_preprocessing_bytes": leaf_bytes+root_bytes+
                    self.encoder.state_bytes, "n_leaves": len(self.leaves),
                "artifact_bytes": len(pickle.dumps(self._export_payload(), protocol=5))}

    def _export_payload(self):
        return {
            "format": "tabdpt-calibration-kl-nested-shards-v1",
            "encoder": self.encoder, "n_classes": self.n_classes,
            "levels": self.levels, "merge_seed": self.merge_seed,
            "leaves": [l.cpu_copy() for l in self.leaves.values()],
            "root_tokens": self.root_tokens.detach().cpu(),
            "root_labels": self.root_labels.detach().cpu(),
            "root_lineage": self.root_lineage,
            "guarantee": "structural shard removal conditional on fixed nondeletable calibration",
        }
    def export(self, path):
        payload = self._export_payload()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as f:
            pickle.dump(payload, f, protocol=5)
        return Path(path).stat().st_size

    @classmethod
    def load(cls, path, device="cuda"):
        # Local artifacts produced by this experiment only: pickle is not an
        # interchange format for untrusted inputs.
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(payload["encoder"], payload["n_classes"], payload["levels"],
                  payload["merge_seed"])
        for leaf in payload["leaves"]:
            leaf.tokens = leaf.tokens.to(device)
            leaf.labels = leaf.labels.to(device)
            obj.leaves[leaf.leaf_id] = leaf
        obj.rebuild()
        assert obj.root_lineage == payload["root_lineage"]
        if not torch.equal(obj.root_tokens.cpu(), payload["root_tokens"]):
            raise AssertionError("Serialized root differs from surviving-leaf reconstruction")
        return obj
