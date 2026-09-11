#!/usr/bin/env python3
"""Training-free query-adaptive sparse context attention for frozen TabDPT (E2c).

SenCache-style serving transplant: because TabDPT's context region never
attends to queries, the per-layer context K/V trajectory is query-independent
and exactly cacheable. This module

1. builds that cache once per task (`build_cache`) — one context-only pass;
2. serves queries against the cache (`query_forward`) either densely
   (numerically equal to the standard forward) or sparsely: each query
   attends to the 64 thinking rows plus its top-m context keys, routed ONCE
   from the layer-1 attention distribution (computed dense anyway) and
   reused for layers 2..32;
3. supports a per-query sensitivity rule (`mass_threshold`): m_q is the
   smallest count whose layer-1 attention mass reaches 1-eps, capped by
   `max_m` — the SenCache-flavored adaptive budget.

No weights are modified; approximation error is controlled by m or eps.
"""

from __future__ import annotations

import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

from latent_context_runtime import TabDPTLatentRuntime


class SparseContextServer:
    def __init__(self, runtime: TabDPTLatentRuntime) -> None:
        self.runtime = runtime
        self.model = runtime.model
        self.n_think = self.model.n_thinking_rows
        self.keys: list[torch.Tensor] = []  # per layer (H, P, hd), post k_norm
        self.values: list[torch.Tensor] = []  # per layer (H, P, hd)
        self.prefix_len = 0
        self.scales: list[float] = []
        self.ctx_tokens: torch.Tensor | None = None  # (n_ctx, d) input tokens

    # ------------------------------------------------------------------
    @torch.no_grad()
    def build_cache(
        self, ctx_tokens: torch.Tensor, ctx_y: torch.Tensor
    ) -> None:
        """Run the context-only trajectory and store per-layer K/V."""
        model = self.model
        n_ctx = ctx_tokens.shape[0]
        prefix_len = self.n_think + n_ctx
        self.prefix_len = prefix_len
        self.keys, self.values, self.scales = [], [], []
        self.ctx_tokens = ctx_tokens.detach().float()

        src = torch.cat(
            [model.thinking_embed, ctx_tokens], dim=0
        ).unsqueeze(0)  # (1, P, d)
        y_col = ctx_y.view(1, n_ctx, 1)
        for layer_index, layer in enumerate(model.transformer_encoder):
            y_emb = model.y_encoders[layer_index](y_col)
            y_emb = torch.cat(
                [y_emb.new_zeros(1, self.n_think, y_emb.shape[-1]), y_emb],
                dim=1,
            )
            h = layer.attn_norm(src)
            q = layer.q_proj(h)
            gate = torch.sigmoid(layer.q_gate(q))
            k = layer.k_proj(h)
            v = layer.v_proj(torch.cat([h, y_emb], dim=-1))
            H, hd = layer.num_heads, layer.head_dim
            q = q.view(1, prefix_len, H, hd).transpose(1, 2)
            k = k.view(1, prefix_len, H, hd).transpose(1, 2)
            v = v.view(1, prefix_len, H, hd).transpose(1, 2)
            q, k = layer.q_norm(q), layer.k_norm(k)
            beta = layer.get_scale_param(
                prefix_len, device=q.device, dtype=q.dtype
            )
            scale = float(beta) / math.sqrt(hd)
            self.keys.append(k.squeeze(0).contiguous())
            self.values.append(v.squeeze(0).contiguous())
            self.scales.append(scale)
            attn = F.scaled_dot_product_attention(q, k, v, scale=scale)
            attn = attn.transpose(1, 2) * gate.view(1, prefix_len, H, 1)
            attn = layer.out_proj(attn.reshape(1, prefix_len, H * hd))
            src = src + attn + layer.ff(layer.ff_norm(src + attn))

    def cache_bytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in zip(self.keys, self.values)
        )

    # ------------------------------------------------------------------
    def _layer_query_qkg(self, layer, x_q: torch.Tensor):
        """Query-side projections for one layer. x_q: (Q, d)."""
        h = layer.attn_norm(x_q)
        q = layer.q_proj(h)
        gate = torch.sigmoid(layer.q_gate(q))
        H, hd = layer.num_heads, layer.head_dim
        q = layer.q_norm(q.view(-1, H, hd))
        return q, gate  # (Q, H, hd), (Q, H)

    @torch.no_grad()
    def query_forward(
        self,
        query_tokens: torch.Tensor,
        n_classes: int,
        *,
        top_m: int | None = None,
        mass_threshold: float | None = None,
        max_m: int = 2048,
        random_m: int | None = None,
        route_layer: int = 0,
        head_agg: str = "mean",
        reroute_layer: int | None = None,
        reroute_m: int | None = None,
        reroute_eps: float | None = None,
        seed: int = 0,
        chunk: int = 512,
    ) -> tuple[torch.Tensor, float]:
        """Serve queries against the cache.

        Returns (log_probs (Q, n_classes), mean context keys attended per
        query per sparse layer). Dense when top_m/mass_threshold/random_m
        are all None.
        """
        outputs = []
        mean_ms = []
        for start in range(0, query_tokens.shape[0], chunk):
            block = query_tokens[start : start + chunk]
            lp, mean_m = self._query_chunk(
                block,
                n_classes,
                top_m=top_m,
                mass_threshold=mass_threshold,
                max_m=max_m,
                random_m=random_m,
                route_layer=route_layer,
                head_agg=head_agg,
                reroute_layer=reroute_layer,
                reroute_m=reroute_m,
                reroute_eps=reroute_eps,
                seed=seed + start,
            )
            outputs.append(lp)
            mean_ms.append(mean_m)
        return torch.cat(outputs, dim=0), float(sum(mean_ms) / len(mean_ms))

    def _query_chunk(
        self,
        block: torch.Tensor,
        n_classes: int,
        *,
        top_m,
        mass_threshold,
        max_m,
        random_m,
        route_layer=0,
        head_agg="mean",
        reroute_layer=None,
        reroute_m=None,
        reroute_eps=None,
        seed=0,
    ) -> tuple[torch.Tensor, float]:
        model = self.model
        n_think, P = self.n_think, self.prefix_len
        n_ctx = P - n_think
        Q = block.shape[0]
        sparse = (
            top_m is not None
            or mass_threshold is not None
            or random_m is not None
        )
        selected: torch.Tensor | None = None  # (Q, S) prefix indices
        mean_m = float(n_ctx)

        if sparse and route_layer == -1 and top_m is not None:
            # kNN routing in the input token space: no dense layers at all
            m = min(top_m, n_ctx)
            distances = torch.cdist(
                block.float(), self.ctx_tokens
            )  # (Q, n_ctx)
            idx = distances.topk(m, dim=-1, largest=False).indices
            think_idx = torch.arange(
                self.n_think, device=idx.device
            ).expand(Q, self.n_think)
            selected = torch.cat([think_idx, idx + self.n_think], dim=1)
            mean_m = float(m)

        src = block  # (Q, d)
        for layer_index, layer in enumerate(model.transformer_encoder):
            k_all = self.keys[layer_index]  # (H, P, hd)
            v_all = self.values[layer_index]
            scale = self.scales[layer_index]
            q, gate = self._layer_query_qkg(layer, src)  # (Q,H,hd),(Q,H)
            H, hd = layer.num_heads, layer.head_dim

            if not sparse or (selected is None and layer_index <= route_layer):
                qh = q.transpose(0, 1)  # (H, Q, hd)
                need_probs = sparse and layer_index == route_layer
                if not need_probs:
                    # dense attention through the fused SDPA kernel (the same
                    # kernel family the memory and uncached arms are served
                    # with); the earlier eager einsum + fp32 softmax path
                    # materialised an (H, Q, P) matrix and was ~50x slower.
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                                      SDPBackend.EFFICIENT_ATTENTION]):
                        attn_h = F.scaled_dot_product_attention(
                            qh.unsqueeze(0).to(k_all.dtype),
                            k_all.unsqueeze(0), v_all.unsqueeze(0),
                            scale=scale).squeeze(0)
                else:
                    # routing layer needs the attention mass: eager path
                    scores = torch.einsum("hqd,hpd->hqp", qh, k_all) * scale
                    probs = torch.softmax(scores.float(), dim=-1)  # (H, Q, P)
                    attn_h = torch.einsum(
                        "hqp,hpd->hqd", probs.to(v_all.dtype), v_all
                    )
                attn = attn_h.transpose(0, 1)  # (Q, H, hd)
                if sparse and layer_index == route_layer:
                    if head_agg == "max":
                        ctx_mass = probs.max(dim=0).values[:, n_think:]
                    else:
                        ctx_mass = probs.mean(dim=0)[:, n_think:]  # (Q, n_ctx)
                    if random_m is not None:
                        m = min(random_m, n_ctx)
                        generator = torch.Generator(device="cpu").manual_seed(
                            seed
                        )
                        idx = torch.stack(
                            [
                                torch.randperm(n_ctx, generator=generator)[:m]
                                for _ in range(Q)
                            ]
                        ).to(block.device)
                        mean_m = float(m)
                    elif top_m is not None:
                        m = min(top_m, n_ctx)
                        idx = ctx_mass.topk(m, dim=-1).indices
                        mean_m = float(m)
                    else:
                        cap = min(max_m, n_ctx)
                        sorted_mass, order = ctx_mass.sort(
                            dim=-1, descending=True
                        )
                        norm = sorted_mass / sorted_mass.sum(
                            dim=-1, keepdim=True
                        ).clamp_min(1e-9)
                        cum = norm.cumsum(dim=-1)
                        need = (
                            (cum < (1.0 - mass_threshold)).sum(dim=-1) + 1
                        ).clamp(max=cap)
                        # all queries in the chunk attend to the max needed m
                        # (padding with duplicates would distort the softmax)
                        m = int(need.max())
                        idx = order[:, :m]
                        mean_m = float(need.float().mean())
                    think_idx = (
                        torch.arange(n_think, device=idx.device)
                        .expand(Q, n_think)
                    )
                    selected = torch.cat([think_idx, idx + n_think], dim=1)
            else:
                # sparse attention over selected prefix positions
                S = selected.shape[1]
                k_sel = k_all[:, selected.reshape(-1), :].view(
                    H, Q, S, hd
                )
                v_sel = v_all[:, selected.reshape(-1), :].view(H, Q, S, hd)
                qh = q.transpose(0, 1).unsqueeze(2)  # (H, Q, 1, hd)
                if reroute_layer is not None and layer_index == reroute_layer:
                    # progressive routing: re-score the current candidates
                    # with this layer's own attention and narrow the set.
                    scores = (
                        torch.einsum("hqd,hqsd->hqs", q.transpose(0, 1), k_sel)
                        * scale
                    )
                    probs = torch.softmax(scores.float(), dim=-1).mean(0)  # (Q,S)
                    keep_think = self.n_think
                    ctx_probs = probs[:, keep_think:]
                    if reroute_eps is not None:
                        sorted_p, order = ctx_probs.sort(-1, descending=True)
                        norm = sorted_p / sorted_p.sum(-1, keepdim=True).clamp_min(
                            1e-9
                        )
                        need = (
                            (norm.cumsum(-1) < (1.0 - reroute_eps)).sum(-1) + 1
                        ).clamp(max=ctx_probs.shape[1])
                        m1 = int(need.max())
                        local = order[:, :m1]
                        mean_m = float(need.float().mean())
                    else:
                        m1 = min(reroute_m, ctx_probs.shape[1])
                        local = ctx_probs.topk(m1, dim=-1).indices
                        mean_m = float(m1)
                    ctx_sel = torch.gather(
                        selected[:, keep_think:], 1, local
                    )
                    think_idx = torch.arange(
                        keep_think, device=selected.device
                    ).expand(Q, keep_think)
                    selected = torch.cat([think_idx, ctx_sel], dim=1)
                    S = selected.shape[1]
                    k_sel = k_all[:, selected.reshape(-1), :].view(H, Q, S, hd)
                    v_sel = v_all[:, selected.reshape(-1), :].view(H, Q, S, hd)
                attn_h = F.scaled_dot_product_attention(
                    qh, k_sel, v_sel, scale=scale
                )  # (H, Q, 1, hd)
                attn = attn_h.squeeze(2).transpose(0, 1)  # (Q, H, hd)

            attn = attn * gate.unsqueeze(-1)
            attn = layer.out_proj(attn.reshape(Q, H * hd))
            src = src + attn + layer.ff(layer.ff_norm(src + attn))

        logits = model.head(src.float())[:, :n_classes]
        return torch.log_softmax(logits, dim=-1), mean_m


# ----------------------------------------------------------------------
def _equivalence_test() -> None:
    """Dense cached serving must match the standard forward."""
    import numpy as np
    from benchmark_context_sweep import build_datasets
    from benchmark_context_depth_grid import development_split
    from tabicl.prior import PriorDataset  # noqa: F401  (env sanity only)
    from sklearn.preprocessing import StandardScaler
    from tabdpt.utils import generate_random_permutation, pad_x

    torch.manual_seed(0)
    runtime = TabDPTLatentRuntime()
    bundle = build_datasets()["digits"]
    X_pool, X_val, y_pool, _ = development_split(bundle, 0.2)
    scaler = StandardScaler().fit(X_pool)
    perm = generate_random_permutation(X_pool.shape[1], 42).numpy()

    def prep(X):
        arr = scaler.transform(X).astype(np.float32)[:, perm]
        return torch.from_numpy(arr).to(runtime.device)

    Xp, Xq = prep(X_pool), prep(X_val[:128])
    stacked = pad_x(torch.cat([Xp, Xq]), runtime.max_features)
    norm = runtime.model_preprocess(stacked, stats_rows=len(y_pool))
    tokens = runtime.encode_rows(norm)
    pool_tok, query_tok = tokens[: len(y_pool)], tokens[len(y_pool) :]
    y_dev = torch.from_numpy(y_pool.astype(np.float32)).to(runtime.device)

    reference = runtime.forward_tokens(
        pool_tok, y_dev, query_tok, 10, precision="fp32"
    )
    server = SparseContextServer(runtime)
    server.build_cache(pool_tok, y_dev)
    dense, _ = server.query_forward(query_tok, 10)
    diff = (dense - reference).abs().max().item()
    print(f"dense cached vs standard forward: max |Δlog-prob| = {diff:.3e}")
    assert diff < 5e-4, "cached dense serving does not match"

    sparse_full, m = server.query_forward(query_tok, 10, top_m=10**9)
    diff2 = (sparse_full - reference).abs().max().item()
    print(f"top-m=all vs standard: max |Δ| = {diff2:.3e} (m={m:.0f})")
    assert diff2 < 5e-4
    print("equivalence PASSED")


if __name__ == "__main__":
    _equivalence_test()
