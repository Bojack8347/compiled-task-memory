#!/usr/bin/env python3
"""Contingent anchored compiler parameterization of independent local leaves.

This module is not part of the primary merger training run. Given a shared
synthetic-only frozen compiler C and fixed labels, optimize512 variables Z via
S(Z)=Z+beta*((C(Z)-Z)-stopgrad(C(Z0)-Z0)). The first actual gradient-enabled
forward supplies the anchor and is reused, so the initial context is unchanged.
Only the shard's rows, fixed calibration, shared frozen weights, and local RNG
enter a leaf; final storage contains S512 and labels, not Z or its anchor.
"""
from contextlib import nullcontext
import time

import numpy as np
import torch
from torch import nn

from deployment_memory_revision import LeafMemory, ordered_stratified_indices, synchronize


class AnchoredLeafMap:
    """One ephemeral, local anchor; shared compiler weights remain frozen."""
    def __init__(self, compiler, beta):
        self.beta = float(beta)
        if not np.isfinite(self.beta) or not 0 <= self.beta <= 1:
            raise ValueError('beta must be finite and in [0,1]')
        self.compiler = compiler
        if self.beta:
            if compiler is None or any(p.requires_grad for p in compiler.parameters()):
                raise ValueError('The shared compiler must have frozen weights')
            if any(module.training for module in compiler.modules()):
                raise ValueError('The shared compiler must be in eval mode')
        self.anchor = None
        self.compiler_calls = 0
        self.initial_output_exact = None

    def __call__(self, variables, labels):
        if self.beta == 0:
            self.initial_output_exact = True
            return variables
        if self.anchor is None and (not torch.is_grad_enabled() or not variables.requires_grad):
            raise ValueError('Initialize the anchor using the first actual gradient-enabled local forward')
        labels_long = labels.long()
        item_types = torch.ones_like(labels_long)
        autocast = (torch.autocast(device_type='cuda',dtype=torch.bfloat16)
                    if variables.device.type == 'cuda' else nullcontext())
        with autocast:
            compiled = self.compiler(variables,labels_long,item_types,variables,labels_long)
        residual = compiled.float()-variables
        self.compiler_calls += 1
        first = self.anchor is None
        if first:
            self.anchor = residual.detach().clone()
        result = variables+self.beta*(residual-self.anchor)
        if first:
            self.initial_output_exact = bool(torch.equal(result.detach(),variables.detach()))
            if not self.initial_output_exact:
                raise AssertionError('Anchored parameterization changed the initial context')
        return result


def compile_composition_leaf(runtime, encoder, raw_frame, y, *, compiler, beta,
        leaf_id, seed, levels=(128,256,512), steps=100, lr=3e-2, kl_weight=1.):
    """Matched local nested CE+OOF-KL compile; only parameterization changes.

    Targets, raw-row initialization, minibatch/prefix RNG, optimizer, schedule
    and clipping match compile_leaf. Extra shared-compiler forward/backward work
    and its ephemeral local anchor are charged to compilation, and disclosed.
    beta0 executes the ordinary variable path without any compiler call.
    """
    if steps < 1:
        raise ValueError('At least one gradient-enabled step is needed to initialize the anchor')
    synchronize(runtime.device)
    start = time.perf_counter()
    pool = encoder.encode(raw_frame,runtime)
    labels = torch.as_tensor(y,dtype=torch.float32,device=runtime.device)
    synchronize(runtime.device)
    encoding_seconds = time.perf_counter()-start
    n_classes = int(runtime._deployment_n_classes)
    n = len(y)
    if n < 2:
        raise ValueError('A shard requires at least two rows for OOF targets')
    rng = np.random.default_rng(seed+1234)
    halves = np.array_split(rng.permutation(n),2)
    teacher = torch.empty(n,n_classes,device=runtime.device)
    teacher_start = time.perf_counter()
    for j,heldout in enumerate(halves):
        context = torch.as_tensor(halves[1-j],device=runtime.device)
        query = torch.as_tensor(heldout,device=runtime.device)
        teacher[query] = runtime.forward_tokens(pool[context],labels[context],pool[query],n_classes)
    synchronize(runtime.device)
    teacher_seconds = time.perf_counter()-teacher_start
    k = max(levels)
    initial = np.resize(ordered_stratified_indices(y,min(k,n),seed),k)
    init_t = torch.as_tensor(initial,device=runtime.device)
    variables = nn.Parameter(pool[init_t].detach().clone().float())
    slot_labels = labels[init_t].clone()
    mapper = AnchoredLeafMap(compiler,beta)
    optimizer = torch.optim.Adam([variables],lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=lr*.05)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimize_start = time.perf_counter()
    for _ in range(steps):
        sample = torch.randint(n,(min(512,n),),generator=generator).to(runtime.device)
        k_step = levels[int(torch.randint(len(levels),(1,),generator=generator))]
        slots = mapper(variables,slot_labels)
        lp = runtime.forward_tokens(slots[:k_step],slot_labels[:k_step],pool[sample],n_classes,enable_grad=True)
        loss = torch.nn.functional.nll_loss(lp,labels[sample].long())
        target = teacher[sample]
        loss = loss+kl_weight*(target.exp()*(target-lp)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([variables],1.)
        optimizer.step()
        scheduler.step()
    # Same gradient-enabled compiler execution path as optimization, detached
    # immediately afterward; avoids changing MHA fastpaths for final storage.
    final = mapper(variables,slot_labels).detach()
    synchronize(runtime.device)
    optimize_seconds = time.perf_counter()-optimize_start
    leaf = LeafMemory(str(leaf_id),final,slot_labels.detach(),n,seed)
    stats = {'encoding_seconds':encoding_seconds,'teacher_seconds':teacher_seconds,
        'optimize_seconds':optimize_seconds,'compile_seconds':time.perf_counter()-start,
        'unique_init_rows':min(k,n),'n_shard_rows':n,'composition_beta':float(beta),
        'initial_output_exact':mapper.initial_output_exact,'compiler_forward_calls':mapper.compiler_calls,
        'trainable_slot_values':variables.numel(),'stored_slot_values':final.numel(),
        'ephemeral_anchor_bytes':0 if mapper.anchor is None else mapper.anchor.numel()*mapper.anchor.element_size(),
        'shared_compiler_frozen':True,'anchor_stored':False,
        'parameterization':'anchored residual; first gradient-enabled residual is detached and reused'}
    return leaf,stats
