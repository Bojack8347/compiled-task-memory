#!/usr/bin/env python3
"""Amortized slot compiler for frozen TabDPT (E4b).

C_phi maps a labeled item set to K latent slots that live in TabDPT's
post-enc_norm token space, in ONE forward pass. Items are either raw row
tokens (compile) or previously compiled slots (merge) — the same module
plays both roles, so the merge operator M_phi is the compiler applied to
the union of two slot sets.

Key properties:
- Slots are initialized at the tokens of a class-stratified item subset and
  keep those items' class scalars, exactly like the E4a per-task oracle.
- Every attention/MLP output projection is zero-initialized, so an untrained
  compiler is the identity: its output equals stratified selection. Training
  can only improve on the E0/E1 baseline, never silently degrade it.
- Class labels enter through an additive class embedding that is added to
  the slot stream before the blocks and subtracted after, so the output
  stays in the token space TabDPT expects while attention still sees labels.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from benchmark_context_depth_grid import nested_stratified_indices


class CompilerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff: int) -> None:
        super().__init__()
        self.cross_norm_q = nn.LayerNorm(d)
        self.cross_norm_kv = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d)
        )
        for attention in (self.cross_attn, self.self_attn):
            nn.init.zeros_(attention.out_proj.weight)
            nn.init.zeros_(attention.out_proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, slots: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        query = self.cross_norm_q(slots)
        key_value = self.cross_norm_kv(items)
        slots = slots + self.cross_attn(
            query, key_value, key_value, need_weights=False
        )[0]
        normed = self.self_norm(slots)
        slots = slots + self.self_attn(normed, normed, normed, need_weights=False)[0]
        slots = slots + self.mlp(self.mlp_norm(slots))
        return slots


class SlotCompiler(nn.Module):
    ITEM_TYPE_ROW = 0
    ITEM_TYPE_SLOT = 1

    def __init__(
        self,
        d: int = 512,
        heads: int = 8,
        ff: int = 1024,
        layers: int = 3,
        max_classes: int = 16,
    ) -> None:
        super().__init__()
        self.d = d
        self.class_embed = nn.Embedding(max_classes, d)
        self.type_embed = nn.Embedding(2, d)
        nn.init.normal_(self.class_embed.weight, std=0.02)
        nn.init.normal_(self.type_embed.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [CompilerBlock(d, heads, ff) for _ in range(layers)]
        )

    def forward(
        self,
        item_tokens: torch.Tensor,  # (N, d)
        item_labels: torch.Tensor,  # (N,) long
        item_types: torch.Tensor,  # (N,) long, 0=row 1=slot
        init_tokens: torch.Tensor,  # (K, d)
        init_labels: torch.Tensor,  # (K,) long
    ) -> torch.Tensor:
        items = (
            item_tokens
            + self.class_embed(item_labels)
            + self.type_embed(item_types)
        ).unsqueeze(0)
        offset = self.class_embed(init_labels)
        slots = (init_tokens + offset).unsqueeze(0)
        for block in self.blocks:
            slots = block(slots, items)
        return slots.squeeze(0) - offset


def compile_rows(
    compiler: SlotCompiler,
    row_tokens: torch.Tensor,
    row_labels: torch.Tensor,  # (N,) long
    k: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-shot compile of raw row tokens into <=k slots."""
    labels_np = row_labels.cpu().numpy()
    quota = min(k, len(labels_np))
    init_idx = nested_stratified_indices(labels_np, quota, seed)
    init_idx_t = torch.as_tensor(init_idx, device=row_tokens.device)
    types = torch.zeros(
        len(labels_np), dtype=torch.long, device=row_tokens.device
    )
    slots = compiler(
        row_tokens,
        row_labels,
        types,
        row_tokens[init_idx_t],
        row_labels[init_idx_t],
    )
    return slots, row_labels[init_idx_t]


def merge_slot_sets(
    compiler: SlotCompiler,
    slot_sets: list[tuple[torch.Tensor, torch.Tensor]],
    k: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge slot sets into <=k slots by re-applying the compiler."""
    tokens = torch.cat([tokens for tokens, _ in slot_sets], dim=0)
    labels = torch.cat([labels for _, labels in slot_sets], dim=0)
    labels_np = labels.cpu().numpy()
    quota = min(k, len(labels_np))
    init_idx = nested_stratified_indices(labels_np, quota, seed)
    init_idx_t = torch.as_tensor(init_idx, device=tokens.device)
    types = torch.ones(len(labels_np), dtype=torch.long, device=tokens.device)
    merged = compiler(
        tokens,
        labels,
        types,
        tokens[init_idx_t],
        labels[init_idx_t],
    )
    return merged, labels[init_idx_t]


def merge_tree(
    compiler: SlotCompiler,
    slot_sets: list[tuple[torch.Tensor, torch.Tensor]],
    k: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced pairwise reduction of many slot sets to <=k slots."""
    level = list(slot_sets)
    depth = 0
    while len(level) > 1:
        next_level = []
        for pair_index in range(0, len(level) - 1, 2):
            next_level.append(
                merge_slot_sets(
                    compiler,
                    [level[pair_index], level[pair_index + 1]],
                    k,
                    seed + 31 * depth + pair_index,
                )
            )
        if len(level) % 2 == 1:
            next_level.append(level[-1])
        level = next_level
        depth += 1
    return level[0]


def save_compiler(path, compiler: SlotCompiler, extra: dict) -> None:
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu()
                for key, value in compiler.state_dict().items()
            },
            "config": {
                "d": compiler.d,
                "heads": compiler.blocks[0].cross_attn.num_heads,
                "ff": compiler.blocks[0].mlp[0].out_features,
                "layers": len(compiler.blocks),
                "max_classes": compiler.class_embed.num_embeddings,
            },
            "extra": extra,
        },
        path,
    )


def load_compiler(path, device: str = "cuda") -> tuple[SlotCompiler, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    compiler = SlotCompiler(**payload["config"]).to(device)
    compiler.load_state_dict(payload["state_dict"])
    compiler.eval()
    return compiler, payload.get("extra", {})
