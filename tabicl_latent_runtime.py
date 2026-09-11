#!/usr/bin/env python3
"""Second-backbone port: compiled latent memory for TabICLv2.

TabICL pipeline: column embedding -> row interaction -> ICL transformer over
row representations, where training labels are ADDED to train-row
representations (`ICLearning.prepare_repr_cache`). A compiled slot is
therefore a single free vector in that label-baked representation space; the
serving path for K slots + Q query representations is exactly

    logits = decoder(ln(tf_icl(cat([slots, R_query]), train_size=K)))

We capture the library's own representations by hooking `icl_predictor`
during a normal `predict_proba` call (single estimator, no feature
shuffles), so preprocessing matches the released pipeline bit-for-bit; the
equivalence test then compares our direct ICL call against the library
output. Compilation = Adam on the K slot vectors against pool NLL, the same
warm-start recipe as on TabDPT.

Honesty note carried into any report: the column/row embedding stages still
require the training table (or the library's fitted cache) to embed incoming
queries, so on TabICL the compiled slots reduce the ICL-stage state and
attention cost, not the embedding-stage state.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class CapturedTask:
    R_train: torch.Tensor  # (N, D) raw train representations (no labels)
    y_train: torch.Tensor  # (N,) float
    n_classes: int


class TabICLLatentRuntime:
    def __init__(self, device: str = "cuda") -> None:
        from tabicl import TabICLClassifier

        self.clf = TabICLClassifier(
            device=device, n_estimators=1, random_state=42,
            use_amp=True,
        )
        self.device = device
        self._captured: dict | None = None
        self._override: dict | None = None
        self.model = None
        self._orig_forward = None

    # ------------------------------------------------------------------
    def _install_hook(self) -> None:
        icl = self.model.icl_predictor
        if self._orig_forward is None:
            self._orig_forward = icl.forward
        runtime = self

        def hooked(R, y_train, return_logits=True, softmax_temperature=0.9,
                   mgr_config=None):
            # NB: the library's _icl_predictions mutates R in place (adds the
            # label embedding to the train portion), so capture a clone here.
            runtime._captured = {
                "R": R.detach().clone(), "y_train": y_train.detach().clone(),
            }
            if runtime._override is not None:
                slots = runtime._override["slots"]
                train_size = y_train.shape[1]
                num_classes = len(torch.unique(y_train[0]))
                R_query = R[:, train_size:]
                merged = torch.cat(
                    [slots.unsqueeze(0).to(R.dtype), R_query], dim=1
                )
                out = runtime.icl_direct(merged, slots.shape[0])
                out = out[..., :num_classes]
                if not return_logits:
                    out = torch.softmax(out / softmax_temperature, dim=-1)
                return out
            return runtime._orig_forward(
                R, y_train, return_logits=return_logits,
                softmax_temperature=softmax_temperature,
                mgr_config=mgr_config,
            )

        icl.forward = hooked

    def icl_direct(self, R_full: torch.Tensor, train_size: int) -> torch.Tensor:
        """decoder(ln(tf_icl(...))) on prepared representations (labels baked)."""
        icl = self.model.icl_predictor
        src = icl.tf_icl(R_full, train_size=train_size)
        if icl.norm_first:
            src = icl.ln(src)
        return icl.decoder(src)[:, train_size:]

    # ------------------------------------------------------------------
    def fit_capture(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_probe: np.ndarray) -> CapturedTask:
        """Fit the library classifier and capture representations for the
        train rows (via a probe predict); returns raw train reps + labels."""
        self.clf.fit(X_train, y_train)
        self.model = self.clf.model_ if hasattr(self.clf, "model_") else self.clf.model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self._install_hook()
        self._override = None
        self._captured = None
        self.clf.predict_proba(X_probe[:2])
        captured = self._captured
        R, y = captured["R"], captured["y_train"]
        train_size = y.shape[1]
        return CapturedTask(
            R_train=R[0, :train_size].float().contiguous(),
            y_train=y[0].float().contiguous(),
            n_classes=len(np.unique(y_train)),
        )

    def query_logits(self, X_query: np.ndarray,
                     slots: torch.Tensor | None) -> np.ndarray:
        """Predict via the library pipeline; if slots is given, the ICL train
        context is replaced by the compiled slots."""
        self._override = None if slots is None else {"slots": slots}
        logits = self.clf.predict_proba(X_query)
        self._override = None
        return np.asarray(logits)

    # ------------------------------------------------------------------
    def bake_labels(self, R: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        icl = self.model.icl_predictor
        with torch.no_grad():
            return R + icl.y_encoder(y.float().unsqueeze(0)).squeeze(0)

    def compile_slots(self, task: CapturedTask, init_idx: np.ndarray,
                      steps: int, seed: int, lr: float = 3e-2,
                      batch_size: int = 512) -> tuple[torch.Tensor, float]:
        """Adam on K label-baked slot vectors against pool NLL."""
        device = task.R_train.device
        baked = self.bake_labels(task.R_train, task.y_train)
        slots = nn.Parameter(
            baked[torch.as_tensor(init_idx, device=device)].detach().clone()
        )
        target = task.y_train.long()
        pool = task.R_train  # raw reps as queries (they get no labels)
        optimizer = torch.optim.Adam([slots], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=lr * 0.05)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        n = pool.shape[0]
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(steps):
            if n > batch_size:
                idx = torch.randperm(n, generator=generator)[:batch_size].to(device)
                queries, batch_target = pool[idx], target[idx]
            else:
                queries, batch_target = pool, target
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                merged = torch.cat(
                    [slots.unsqueeze(0), queries.unsqueeze(0)], dim=1)
                logits = self.icl_direct(merged, slots.shape[0])
            loss = torch.nn.functional.cross_entropy(
                logits[0, :, : task.n_classes].float(), batch_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([slots], 1.0)
            optimizer.step()
            scheduler.step()
        torch.cuda.synchronize()
        return slots.detach(), time.perf_counter() - start


# ----------------------------------------------------------------------
def _selftest() -> None:
    from benchmark_context_sweep import build_datasets
    from benchmark_context_depth_grid import nested_stratified_indices
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(0)
    runtime = TabICLLatentRuntime()
    bundle = build_datasets()["digits"]
    task = runtime.fit_capture(bundle.X_train, bundle.y_train, bundle.X_test)
    print(f"captured train reps: {tuple(task.R_train.shape)}")

    # equivalence: slots == all baked train reps must reproduce the library
    baked = runtime.bake_labels(task.R_train, task.y_train)
    lib = runtime.query_logits(bundle.X_test[:256], None)
    ours = runtime.query_logits(bundle.X_test[:256], baked)
    diff = np.abs(ours - lib).max()
    print(f"identity-slot vs library max |Δ| = {diff:.3e}")
    assert diff < 5e-2, "ICL injection mismatch"

    # compile K=64 and compare against stratified rows
    y = bundle.y_train
    sel = nested_stratified_indices(y, 64, 42)
    slots, seconds = runtime.compile_slots(task, sel, steps=50, seed=42)
    rows_logits = runtime.query_logits(bundle.X_test, baked[
        torch.as_tensor(sel, device=slots.device)])
    ours_logits = runtime.query_logits(bundle.X_test, slots)
    full_logits = runtime.query_logits(bundle.X_test, None)

    def auc(lg):
        from scipy.special import softmax
        proba = softmax(np.asarray(lg), axis=1)
        return roc_auc_score(bundle.y_test, proba, multi_class="ovr",
                             average="macro", labels=np.arange(proba.shape[1]))

    print(f"full={auc(full_logits):.4f} rows64={auc(rows_logits):.4f} "
          f"compiled64={auc(ours_logits):.4f} (compile {seconds:.1f}s)")
    print("selftest PASSED")


if __name__ == "__main__":
    _selftest()
