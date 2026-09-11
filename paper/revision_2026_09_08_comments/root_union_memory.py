"""Operational union serving: one contiguous slot array, no duplicate root.

This is a storage/serving adapter for already compiled, immutable leaves.
No optimization, training rows, calibration fitting, or model weights live here.
The shard dictionaries contain scalar metadata and offsets, never tensor copies.
"""
from __future__ import annotations

import copy
import hashlib
import pickle
import time
from pathlib import Path

import torch

from deployment_memory_revision import synchronize, tensor_bytes


class UnionMemory:
    FORMAT = "tabdpt-contiguous-leaf-union-v1"

    def __init__(self, encoder, n_classes, tokens, labels, shards, provenance=None):
        self.encoder = encoder
        self.n_classes = int(n_classes)
        self.tokens = tokens
        self.labels = labels
        self.shards = copy.deepcopy(shards)
        self.provenance = dict(provenance or {})
        self.validate()

    def validate(self):
        position = 0
        ids = []
        for shard in self.shards:
            assert shard["start"] == position
            assert shard["stop"] > position
            position = shard["stop"]
            ids.append(shard["leaf_id"])
        assert len(ids) == len(set(ids))
        assert position == len(self.tokens) == len(self.labels)
        assert self.tokens.is_contiguous() and self.labels.is_contiguous()
        assert self.tokens.dtype == self.labels.dtype == torch.float32

    @classmethod
    def from_original_payload(cls, payload, provenance=None):
        leaves = sorted(payload["leaves"], key=lambda leaf: leaf.leaf_id)
        shards = []
        start = 0
        for leaf in leaves:
            stop = start + len(leaf.tokens)
            shards.append(dict(leaf_id=leaf.leaf_id, start=start, stop=stop,
                               rows_compiled=leaf.rows_compiled,
                               compile_seed=leaf.compile_seed))
            start = stop
        return cls(payload["encoder"], payload["n_classes"],
                   torch.cat([leaf.tokens for leaf in leaves]),
                   torch.cat([leaf.labels for leaf in leaves]), shards, provenance)

    def fingerprint(self, shard):
        h = hashlib.sha256(shard["leaf_id"].encode())
        for tensor in (self.tokens, self.labels):
            h.update(tensor[shard["start"]:shard["stop"]].detach().cpu()
                     .contiguous().numpy().tobytes())
        return h.hexdigest()

    def fingerprints(self):
        return {shard["leaf_id"]: self.fingerprint(shard) for shard in self.shards}

    def predict(self, raw_frame, runtime):
        query = self.encoder.encode(raw_frame, runtime)
        return runtime.forward_tokens(self.tokens, self.labels, query, self.n_classes)

    def clone(self):
        return type(self)(self.encoder, self.n_classes, self.tokens.clone(),
                          self.labels.clone(), self.shards, self.provenance)

    def delete(self, leaf_id):
        if leaf_id not in {s["leaf_id"] for s in self.shards}:
            raise KeyError(leaf_id)
        kept = [s for s in self.shards if s["leaf_id"] != leaf_id]
        if not kept:
            raise ValueError("Cannot serve an empty union")
        synchronize(self.tokens.device)
        start_time = time.perf_counter()
        # Allocate new compact arrays: views alone would retain the removed
        # shard's underlying storage. Concatenation occurs only at update time.
        tokens = torch.cat([self.tokens[s["start"]:s["stop"]] for s in kept])
        labels = torch.cat([self.labels[s["start"]:s["stop"]] for s in kept])
        shards, start = [], 0
        for old in kept:
            stop = start + old["stop"] - old["start"]
            shards.append({**old, "start": start, "stop": stop})
            start = stop
        self.tokens, self.labels, self.shards = tokens, labels, shards
        synchronize(self.tokens.device)
        return time.perf_counter() - start_time

    def state_accounting(self):
        values = tensor_bytes(self.tokens) + tensor_bytes(self.labels)
        return {"leaf_tensor_bytes": values, "root_tensor_bytes": 0,
                "preprocessing_bytes": self.encoder.state_bytes,
                "total_task_state_bytes": values + self.encoder.state_bytes,
                "retained_raw_bytes": 0, "n_shards": len(self.shards)}

    def export(self, path):
        payload = {"format": self.FORMAT, "encoder": self.encoder,
                   "n_classes": self.n_classes,
                   "tokens": self.tokens.detach().cpu(),
                   "labels": self.labels.detach().cpu(), "shards": self.shards,
                   "provenance": self.provenance}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(payload, f, protocol=5)
        return path.stat().st_size

    @classmethod
    def load(cls, path, device="cuda"):
        # Trusted local outputs from this study only.
        with Path(path).open("rb") as f:
            p = pickle.load(f)
        if p["format"] != cls.FORMAT:
            raise ValueError("Unsupported union artifact")
        return cls(p["encoder"], p["n_classes"], p["tokens"].to(device),
                   p["labels"].to(device), p["shards"], p["provenance"])
