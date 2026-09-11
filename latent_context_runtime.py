#!/usr/bin/env python3
"""Latent-context runtime for the frozen TabDPT checkpoint (E4a pilot).

A "latent context" replaces the K raw context rows of TabDPT with K free
vectors that live directly in the model's post-`enc_norm` token space, plus a
fixed per-slot class scalar consumed by the frozen per-layer y-encoders. The
transformer, y-encoders, thinking rows, and head are never modified, so a
K-slot latent context has exactly the same serving shape, latency, and
attention cost as a K-row raw context.

This module provides:
- an exact re-implementation of the TabDPT forward pass that accepts
  pre-encoded context tokens (`forward_tokens`), validated against the
  released library forward to float tolerance;
- the shared preprocessing path (model-internal clip/normalize/clip with an
  explicit statistics region) so raw-row and latent arms are directly
  comparable;
- per-dataset latent-slot optimization through the frozen model
  (`compile_latents`), which is the "one-shot compiler oracle" for E4: it
  upper-bounds what an amortized compiler could produce at the same K.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from tabdpt.utils import clip_outliers, normalize_data


@dataclass
class CompileResult:
    tokens: torch.Tensor  # (K, d) float32, detached
    slot_labels: torch.Tensor  # (K,) float32
    optimize_seconds: float
    steps: int
    final_train_nll: float
    history: list[dict] = field(default_factory=list)
    # step -> (tokens snapshot, cumulative wall seconds up to that step)
    snapshots: dict[int, tuple[torch.Tensor, float]] = field(
        default_factory=dict
    )


class TabDPTLatentRuntime:
    """Frozen TabDPT with token-level context injection."""

    def __init__(self, device: str = "cuda") -> None:
        from tabdpt import TabDPTClassifier

        # use_flash=False so the library forward stays FP32-eager for the
        # equivalence test; our own execution context controls precision.
        self.estimator = TabDPTClassifier(
            device=device,
            use_flash=False,
            compile=False,
            context_reduction="subsample-balanced",
            verbose=False,
        )
        self.model = self.estimator.model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = device
        self.d = self.model.ninp
        self.n_think = self.model.n_thinking_rows
        self.max_features = self.model.num_features
        self.max_num_classes = self.model.n_out
        self.installed_parameters = sum(
            p.numel() for p in self.model.parameters()
        )

    # ------------------------------------------------------------------
    # preprocessing and encoding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def model_preprocess(
        self, x: torch.Tensor, stats_rows: int
    ) -> torch.Tensor:
        """Replicates the model-internal eval-mode preprocessing.

        `x` is (T, F_pad) float32 on device; the first `stats_rows` rows are
        the statistics region (the model uses its context region). Returns
        the normalized (T, F_pad) tensor in float32.
        """
        data = x[:, None, :]
        data = clip_outliers(data, stats_rows, n_sigma=self.model.clip_sigma)
        data = normalize_data(data, stats_rows)
        data = clip_outliers(data, stats_rows, n_sigma=self.model.clip_sigma)
        data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        return data[:, 0, :]

    @torch.no_grad()
    def encode_rows(self, x_norm: torch.Tensor) -> torch.Tensor:
        """encoder + enc_norm in FP32: (T, F_pad) -> (T, d) tokens."""
        return self.model.enc_norm(self.model.encoder(x_norm))

    # ------------------------------------------------------------------
    # forward with injected context tokens
    # ------------------------------------------------------------------
    def _forward_once(
        self,
        ctx_tokens: torch.Tensor,
        ctx_y: torch.Tensor,
        query_tokens: torch.Tensor,
        n_classes: int,
    ) -> torch.Tensor:
        model = self.model
        n_ctx = ctx_tokens.shape[0]
        n_query = query_tokens.shape[0]
        n_think = self.n_think

        src = torch.cat(
            [
                model.thinking_embed.unsqueeze(1),
                ctx_tokens.unsqueeze(1),
                query_tokens.unsqueeze(1),
            ],
            dim=0,
        )
        y_col = ctx_y.view(n_ctx, 1, 1)
        eval_pos = n_ctx + n_think
        for layer_index, layer in enumerate(model.transformer_encoder):
            y_emb = model.y_encoders[layer_index](y_col)
            y_emb = torch.cat(
                [y_emb.new_zeros(n_think, 1, y_emb.shape[-1]), y_emb], dim=0
            )
            src = src + layer(src, y_emb, eval_pos)
        logits = model.head(src[eval_pos:].float())
        logits = logits[..., : n_classes]
        return torch.log_softmax(logits.squeeze(1), dim=-1)[:n_query]

    def forward_tokens(
        self,
        ctx_tokens: torch.Tensor,
        ctx_y: torch.Tensor,
        query_tokens: torch.Tensor,
        n_classes: int,
        precision: str = "bf16_flash",
        query_chunk: int = 1024,
        enable_grad: bool = False,
    ) -> torch.Tensor:
        grad_ctx = nullcontext() if enable_grad else torch.no_grad()
        outputs: list[torch.Tensor] = []
        with grad_ctx:
            for start in range(0, query_tokens.shape[0], query_chunk):
                chunk = query_tokens[start : start + query_chunk]
                if precision == "bf16_flash":
                    with torch.autocast(
                        device_type="cuda", dtype=torch.bfloat16
                    ), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        out = self._forward_once(
                            ctx_tokens, ctx_y, chunk, n_classes
                        )
                else:
                    out = self._forward_once(ctx_tokens, ctx_y, chunk, n_classes)
                outputs.append(out.float())
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # latent-slot compilation
    # ------------------------------------------------------------------
    def compile_latents(
        self,
        pool_tokens: torch.Tensor,
        pool_y: torch.Tensor,
        init_indices: np.ndarray | None,
        n_classes: int,
        *,
        steps: int = 400,
        lr: float = 3e-2,
        batch_size: int = 512,
        seed: int = 0,
        precision: str = "bf16_flash",
        eval_every: int = 50,
        eval_tokens: torch.Tensor | None = None,
        eval_y: torch.Tensor | None = None,
        init_tokens: torch.Tensor | None = None,
        init_labels: torch.Tensor | None = None,
        snapshot_steps: list[int] | None = None,
        nested_levels: list[int] | None = None,
    ) -> CompileResult:
        """Optimize K latent slot tokens against pool NLL (ICD-style).

        The slots are initialized at the encoded tokens of `init_indices`
        rows (or at explicit `init_tokens`/`init_labels`, e.g. an amortized
        compiler's output) and keep the corresponding class labels as fixed
        slot scalars. No validation-based selection: fixed step budget,
        final iterate.
        """
        device = pool_tokens.device
        if init_tokens is not None:
            latents = nn.Parameter(init_tokens.detach().clone().float())
            slot_labels = init_labels.detach().clone().float()
        else:
            latents = nn.Parameter(
                pool_tokens[init_indices].detach().clone().float()
            )
            slot_labels = pool_y[init_indices].detach().clone().float()
        n_pool = pool_tokens.shape[0]
        optimizer = torch.optim.Adam([latents], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=lr * 0.05
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        target = pool_y.long()
        history: list[dict] = []
        snapshots: dict[int, tuple[torch.Tensor, float]] = {}
        snapshot_set = set(snapshot_steps or [])
        final_train_nll = float("nan")

        start_time = time.perf_counter()
        for step in range(steps):
            if n_pool > batch_size:
                idx = torch.randperm(n_pool, generator=generator)[:batch_size]
                idx = idx.to(device)
                batch_tokens = pool_tokens[idx]
                batch_target = target[idx]
            else:
                batch_tokens = pool_tokens
                batch_target = target
            if nested_levels:
                # anytime training: a random budget prefix serves this step,
                # so every prefix of the ordered slots is a valid context
                level = nested_levels[
                    int(torch.randint(len(nested_levels), (1,), generator=generator))
                ]
                active = latents[:level]
                active_labels = slot_labels[:level]
            else:
                active = latents
                active_labels = slot_labels
            if precision == "bf16_flash":
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16
                ), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    log_probs = self._forward_once(
                        active, active_labels, batch_tokens, n_classes
                    )
            else:
                log_probs = self._forward_once(
                    active, active_labels, batch_tokens, n_classes
                )
            loss = torch.nn.functional.nll_loss(log_probs, batch_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([latents], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            final_train_nll = float(loss.detach())

            if (step + 1) in snapshot_set:
                torch.cuda.synchronize()
                snapshots[step + 1] = (
                    latents.detach().clone(),
                    time.perf_counter() - start_time,
                )

            if eval_every and (step % eval_every == 0 or step == steps - 1):
                record = {"step": step, "train_nll": final_train_nll}
                if eval_tokens is not None and eval_y is not None:
                    with torch.no_grad():
                        eval_lp = self.forward_tokens(
                            latents.detach(),
                            slot_labels,
                            eval_tokens,
                            n_classes,
                            precision=precision,
                        )
                        record["eval_nll"] = float(
                            torch.nn.functional.nll_loss(
                                eval_lp, eval_y.long()
                            )
                        )
                history.append(record)
        torch.cuda.synchronize()
        optimize_seconds = time.perf_counter() - start_time
        return CompileResult(
            tokens=latents.detach().clone(),
            slot_labels=slot_labels,
            optimize_seconds=optimize_seconds,
            steps=steps,
            final_train_nll=final_train_nll,
            history=history,
            snapshots=snapshots,
        )


# ----------------------------------------------------------------------
# equivalence self-test against the released library forward
# ----------------------------------------------------------------------
def _equivalence_test() -> None:
    from sklearn.preprocessing import StandardScaler

    from benchmark_context_sweep import build_datasets
    from benchmark_context_depth_grid import (
        development_split,
        nested_stratified_indices,
    )
    from tabdpt.utils import generate_random_permutation, pad_x

    torch.manual_seed(0)
    runtime = TabDPTLatentRuntime()
    bundle = build_datasets()["digits"]
    X_pool, X_val, y_pool, y_val = development_split(bundle, 0.2)
    k = 64
    seed = 42
    selected = nested_stratified_indices(y_pool, k, seed)

    # Library path: normalizer=None estimator on pre-scaled data.
    from tabdpt import TabDPTClassifier

    scaler = StandardScaler().fit(X_pool)
    Xc = scaler.transform(X_pool[selected]).astype(np.float32)
    Xq = scaler.transform(bundle.X_test[:128]).astype(np.float32)
    library = TabDPTClassifier(
        device="cuda",
        use_flash=False,
        compile=False,
        normalizer=None,
        context_reduction="subsample-balanced",
        verbose=False,
    )
    library.fit(Xc, y_pool[selected])
    lib_logits = library.predict_proba(
        Xq, context_size=None, batch_size=len(Xq), return_logits=True, seed=seed
    )

    # Our path: same scaled arrays, same feature permutation, ctx-stats.
    n_features = Xc.shape[1]
    perm = generate_random_permutation(n_features, seed).numpy()
    Xc_p = torch.from_numpy(Xc[:, perm]).to(runtime.device)
    Xq_p = torch.from_numpy(Xq[:, perm]).to(runtime.device)
    stacked = torch.cat([Xc_p, Xq_p], dim=0)
    stacked = pad_x(stacked, runtime.max_features)
    norm = runtime.model_preprocess(stacked, stats_rows=k)
    tokens = runtime.encode_rows(norm)
    ctx_y = torch.from_numpy(y_pool[selected].astype(np.float32)).to(
        runtime.device
    )
    ours = runtime.forward_tokens(
        tokens[:k],
        ctx_y,
        tokens[k:],
        n_classes=10,
        precision="fp32",
    )
    diff = np.abs(ours.cpu().numpy() - lib_logits).max()
    print(f"max |log-prob| difference vs library forward: {diff:.3e}")
    assert diff < 5e-4, "forward re-implementation does not match library"
    print("equivalence test PASSED")


if __name__ == "__main__":
    _equivalence_test()
