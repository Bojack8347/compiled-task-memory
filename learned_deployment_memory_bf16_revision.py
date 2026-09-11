"""Precision-matched learned root reconstruction for the revised pilot.

The synthetic training and validation compiler forwards use CUDA BF16
``autocast``. Apply that same policy only to root reconstruction. Query encoding
and prediction retain their existing independent runtime precision policies.
CPU reconstruction explicitly disables autocast and preserves full-precision
compiler arithmetic. This is a serving precision correction, not another arm.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import torch

from learned_deployment_memory_revision import LearnedDeploymentMemory

MERGER_PRECISION = 'cuda_bfloat16_rebuild_cpu_full_precision_v1'


class BF16LearnedDeploymentMemory(LearnedDeploymentMemory):
    """Canonical surviving-leaf reconstruction with the trained CUDA policy."""

    merger_precision = MERGER_PRECISION

    def rebuild(self):
        # Match functional_merge's execution-device selection. Do not cast the
        # fitted encoder, leaf state, compiler weights, or prediction runtime.
        floating = [p for p in self.compiler.parameters() if p.is_floating_point()]
        if not floating:
            floating = [b for b in self.compiler.buffers() if b.is_floating_point()]
        if floating:
            device = floating[0].device
        elif self.leaves:
            device = self.leaves[sorted(self.leaves)[0]].tokens.device
        else:
            device = torch.device('cpu')
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == 'cuda'):
            return super().rebuild()

    def _export_payload(self, *, embed_merger=False):
        payload = super()._export_payload(embed_merger=embed_merger)
        payload['merger_precision'] = MERGER_PRECISION
        return payload

    @classmethod
    def load(cls, path, device='cuda', *, merger_path=None, compiler_factory=None,
             expected_backbone_identity=None):
        # Trusted local experiment artifacts only, as in the parent serializer.
        # Reject legacy FP32 exports rather than silently reinterpreting them.
        with Path(path).open('rb') as handle:
            payload = pickle.load(handle)
        if payload.get('merger_precision') != MERGER_PRECISION:
            raise ValueError('Learned memory merger precision is missing or incompatible')
        # The inherited classmethod constructs cls, so its reconstruction and
        # exact serialized-root check dispatch through our precision policy.
        return super().load(path, device, merger_path=merger_path,
                            compiler_factory=compiler_factory,
                            expected_backbone_identity=expected_backbone_identity)
