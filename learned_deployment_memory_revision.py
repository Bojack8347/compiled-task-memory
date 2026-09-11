"""One shared learned correction of the canonical surviving-leaf union.

The functional helper is differentiable. The deployment wrapper owns a frozen
compiler copy and rebuilds from surviving leaves only. Root lineage describes
initialization slots: corrected tokens can depend on every surviving leaf.
Shared merger weights are accounted separately and referenced by default in
exports, like the external frozen prediction backbone. Local pickle exports
are intended only for trusted artifacts produced by these experiments.
"""
from __future__ import annotations

import copy
import hashlib
import io
import math
import pickle
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deployment_memory_revision import (
    DeploymentMemory, LeafMemory, ordered_stratified_indices, synchronize,
    tensor_bytes,
)
from slot_compiler import SlotCompiler

FORMAT = 'tabdpt-calibration-learned-union-merger-v1'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compiler_state_sha256(compiler):
    """Device-independent exact identity of parameters and persistent buffers."""
    h=hashlib.sha256()
    for name,value in sorted(compiler.state_dict().items()):
        if not torch.is_tensor(value):
            raise TypeError('Compiler state must contain tensors only')
        value=value.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def compiler_config(compiler):
    if not isinstance(compiler, SlotCompiler) or not compiler.blocks:
        raise ValueError('Pass compiler_config explicitly for a custom compiler')
    return dict(d=compiler.d,heads=compiler.blocks[0].cross_attn.num_heads,
                ff=compiler.blocks[0].mlp[0].out_features,layers=len(compiler.blocks),
                max_classes=compiler.class_embed.num_embeddings)


def _validate_beta(beta):
    beta=float(beta)
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('Residual beta must be finite and in [0,1]')
    return beta


def _leaf_tensors(key, leaf, *, n_classes=None, width=None):
    if not isinstance(key,str) or not key:
        raise ValueError('Leaf identities must be nonempty strings')
    if isinstance(leaf,LeafMemory):
        if leaf.leaf_id != key:
            raise ValueError('Mapping key and leaf identity disagree')
        tokens,labels=leaf.tokens,leaf.labels
    else:
        if not isinstance(leaf,(tuple,list)) or len(leaf)!=2:
            raise TypeError('Each leaf must be LeafMemory or (tokens, labels)')
        tokens,labels=leaf
    if (not torch.is_tensor(tokens) or not torch.is_tensor(labels)
            or tokens.ndim!=2 or not len(tokens) or labels.shape!=(len(tokens),)
            or not tokens.is_floating_point() or labels.is_complex()
            or not torch.isfinite(tokens).all() or not torch.isfinite(labels).all()):
        raise ValueError('Leaves need finite floating token matrices and finite aligned labels')
    if width is not None and tokens.shape[1]!=width:
        raise ValueError('Leaf token width differs from the compiler width')
    if labels.is_floating_point() and not torch.equal(labels,labels.round()):
        raise ValueError('Slot labels must be integer-valued class identities')
    if (labels<0).any() or (n_classes is not None and (labels>=n_classes).any()):
        raise ValueError('Slot label is outside the global class vocabulary')
    return tokens,labels


def functional_merge(compiler, leaves: Mapping, *, k=512, seed=2027,
                     beta=1., preserve_single_leaf=True, n_classes=None):
    """Return (tokens, fixed labels, initialization lineage), preserving gradients.

    Canonical order and root initialization exactly follow DeploymentMemory.
    The compiler sees all union items with type=1, never a previous root. Beta
    zero skips the compiler entirely and is exact selection, including dtype.
    This helper does not change the caller's compiler mode or requires_grad.
    """
    beta=_validate_beta(beta)
    if not isinstance(leaves,Mapping) or not leaves:
        raise ValueError('At least one surviving leaf is required')
    if not isinstance(k,int) or isinstance(k,bool) or k<=0:
        raise ValueError('k must be a positive integer')
    if n_classes is not None and (not isinstance(n_classes,int) or n_classes<2):
        raise ValueError('n_classes must be an integer at least two')
    if any(not isinstance(key,str) or not key for key in leaves):
        raise ValueError('Leaf identities must be nonempty strings')
    width=getattr(compiler,'d',None)
    ordered=[]
    for key in sorted(leaves):
        tokens,labels=_leaf_tensors(key,leaves[key],n_classes=n_classes,width=width)
        ordered.append((key,tokens,labels))
    if len({tokens.shape[1] for _,tokens,_ in ordered})!=1:
        raise ValueError('All surviving leaves must have the same token width')
    # The first canonical leaf defines the output device. torch.cat retains its
    # usual dtype promotion, so matching baseline leaves are unchanged.
    output_device=ordered[0][1].device
    union_tokens=torch.cat([tokens.to(output_device) for _,tokens,_ in ordered])
    union_labels=torch.cat([labels.to(output_device) for _,_,labels in ordered])
    if len(union_labels)<k:
        raise ValueError('The surviving union cannot supply the requested root budget')
    lineage=[(key,j) for key,_,labels in ordered for j in range(len(labels))]
    if len(ordered)==1 and preserve_single_leaf:
        return union_tokens,union_labels,lineage
    indices=ordered_stratified_indices(union_labels.detach().to(device='cpu',dtype=torch.long).numpy(),k,int(seed))
    take=torch.as_tensor(indices,device=output_device,dtype=torch.long)
    initial=union_tokens[take]
    labels=union_labels[take]
    lineage=[lineage[j] for j in indices]
    if beta==0:
        return initial,labels,lineage
    state=[p for p in compiler.parameters() if p.is_floating_point()]
    if not state:
        state=[b for b in compiler.buffers() if b.is_floating_point()]
    work_device=state[0].device if state else output_device
    work_dtype=state[0].dtype if state else union_tokens.dtype
    if any(t.device!=work_device or t.dtype!=work_dtype for t in state):
        raise ValueError('Compiler floating parameters/buffers must share device and dtype')
    max_classes=getattr(getattr(compiler,'class_embed',None),'num_embeddings',None)
    if max_classes is not None and int(union_labels.max())>=max_classes:
        raise ValueError('Slot labels exceed the compiler class-embedding capacity')
    items=union_tokens.to(device=work_device,dtype=work_dtype)
    item_labels=union_labels.to(device=work_device,dtype=torch.long)
    init=initial.to(device=work_device,dtype=work_dtype)
    init_labels=labels.to(device=work_device,dtype=torch.long)
    item_types=torch.ones(len(items),device=work_device,dtype=torch.long)
    compiled=compiler(items,item_labels,item_types,init,init_labels)
    if (not torch.is_tensor(compiled) or compiled.shape!=init.shape
            or not compiled.is_floating_point() or not torch.isfinite(compiled).all()):
        raise ValueError('Compiler returned an invalid root tensor')
    correction=(compiled-init).to(device=output_device,dtype=initial.dtype)
    merged=initial+beta*correction
    if not torch.isfinite(merged).all():
        raise ValueError('Residual blending produced a nonfinite root')
    return merged,labels,lineage


class LearnedDeploymentMemory(DeploymentMemory):
    """Frozen learned root, independently reconstructed from surviving leaves."""
    def __init__(self, encoder, n_classes, compiler, levels=(128,256,512),
                 merge_seed=2027, *, beta=1., preserve_single_leaf=True,
                 compiler_config=None, checkpoint_path=None, backbone_identity=None):
        levels=tuple(levels)
        if (not levels or any(not isinstance(k,int) or k<=0 for k in levels)
                or tuple(sorted(set(levels)))!=levels):
            raise ValueError('Levels must be distinct positive increasing integers')
        if not isinstance(n_classes,int) or n_classes<2:
            raise ValueError('n_classes must be an integer at least two')
        super().__init__(copy.deepcopy(encoder),n_classes,levels,int(merge_seed))
        self.compiler=copy.deepcopy(compiler)
        self.compiler.eval().requires_grad_(False)
        self.compiler_config=copy.deepcopy(compiler_config if compiler_config is not None else globals()['compiler_config'](compiler))
        self.compiler_kind=compiler.__class__.__module__+'.'+compiler.__class__.__qualname__
        self.beta=_validate_beta(beta)
        self.preserve_single_leaf=bool(preserve_single_leaf)
        self.backbone_identity=copy.deepcopy(backbone_identity)
        self.merger_state_sha256=compiler_state_sha256(self.compiler)
        self.checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None
        self.merger_checkpoint_sha256=_sha(self.checkpoint_path) if self.checkpoint_path else None
        if self.checkpoint_path:
            payload=torch.load(self.checkpoint_path,map_location='cpu',weights_only=True)
            probe=copy.deepcopy(self.compiler).cpu()
            if payload.get('config')!=self.compiler_config:
                raise ValueError('Shared checkpoint configuration differs from the compiler')
            probe.load_state_dict(payload['state_dict'],strict=True)
            if compiler_state_sha256(probe)!=self.merger_state_sha256:
                raise ValueError('Shared checkpoint weights differ from the compiler')

    def rebuild(self):
        self.compiler.eval().requires_grad_(False)
        with torch.no_grad():
            tokens,labels,lineage=functional_merge(self.compiler,self.leaves,k=max(self.levels),
                seed=self.merge_seed,beta=self.beta,preserve_single_leaf=self.preserve_single_leaf,
                n_classes=self.n_classes)
            self.root_tokens=tokens.detach().clone()
            self.root_labels=labels.detach().clone()
        self.root_lineage=lineage
        self.root_initialization_lineage=list(lineage)
        synchronize(tokens.device)

    def add(self, leaf):
        if not isinstance(leaf,LeafMemory):
            raise TypeError('Deployment add expects a LeafMemory')
        _leaf_tensors(leaf.leaf_id,leaf,n_classes=self.n_classes,width=getattr(self.compiler,'d',None))
        if len(leaf.labels)!=max(self.levels):
            raise ValueError('Each deployed leaf must contain exactly the largest prefix budget')
        if leaf.leaf_id in self.leaves:
            raise ValueError('Duplicate leaf: '+leaf.leaf_id)
        synchronize(leaf.tokens.device)
        start=time.perf_counter()
        owned=LeafMemory(leaf.leaf_id,leaf.tokens.detach().clone(),leaf.labels.detach().clone(),
                         leaf.rows_compiled,leaf.compile_seed)
        self.leaves[leaf.leaf_id]=owned
        try:
            self.rebuild()
        except Exception:
            del self.leaves[leaf.leaf_id]
            raise
        return time.perf_counter()-start

    def delete(self, leaf_id):
        leaf_id=str(leaf_id)
        if leaf_id not in self.leaves:
            raise KeyError(leaf_id)
        if len(self.leaves)==1:
            raise ValueError('Cannot delete the last serving leaf')
        synchronize(self.root_tokens.device)
        start=time.perf_counter()
        removed=self.leaves.pop(leaf_id)
        try:
            self.rebuild()
        except Exception:
            self.leaves[leaf_id]=removed
            raise
        return time.perf_counter()-start

    def context(self,k):
        if self.root_tokens is None:
            raise ValueError('Memory has no serving root')
        return super().context(k)

    def predict(self,raw_frame,runtime,k):
        self.compiler.eval().requires_grad_(False)
        model=getattr(runtime,'model',None)
        if isinstance(model,nn.Module):
            model.eval()
        with torch.no_grad():
            return super().predict(raw_frame,runtime,k)

    def _export_payload(self, *, embed_merger=False):
        if self.root_tokens is None:
            raise ValueError('Cannot export an empty memory')
        if compiler_state_sha256(self.compiler)!=self.merger_state_sha256:
            raise ValueError('Frozen merger state was modified')
        if not embed_merger and self.checkpoint_path is None:
            raise ValueError('Reference export needs checkpoint_path; use embed_merger=True for local embedded state')
        if self.checkpoint_path and _sha(self.checkpoint_path)!=self.merger_checkpoint_sha256:
            raise ValueError('Shared merger checkpoint changed since memory creation')
        payload=super()._export_payload()
        payload.update(format=FORMAT,leaves=[self.leaves[k].cpu_copy() for k in sorted(self.leaves)],
            beta=self.beta,preserve_single_leaf=self.preserve_single_leaf,
            compiler_config=self.compiler_config,compiler_kind=self.compiler_kind,
            merger_state_sha256=self.merger_state_sha256,
            merger_checkpoint_sha256=self.merger_checkpoint_sha256,
            merger_checkpoint_path=self.checkpoint_path,backbone_identity=self.backbone_identity,
            root_initialization_lineage=list(self.root_lineage),
            lineage_semantics='initialization only; learned corrections depend on the surviving union',
            merge_semantics='one shared correction on the canonical surviving-leaf union; no previous-root warm start',
            merger_state_dict=({k:v.detach().cpu().clone() for k,v in self.compiler.state_dict().items()}
                               if embed_merger else None))
        return payload

    def export(self,path,*,embed_merger=False):
        payload=self._export_payload(embed_merger=embed_merger)
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as handle:
            pickle.dump(payload,handle,protocol=5)
        return path.stat().st_size

    def state_accounting(self):
        if self.root_tokens is None:
            raise ValueError('Memory has no serving root')
        leaf_bytes=sum(tensor_bytes(l.tokens)+tensor_bytes(l.labels) for l in self.leaves.values())
        root_bytes=tensor_bytes(self.root_tokens)+tensor_bytes(self.root_labels)
        shared_bytes=sum(tensor_bytes(t) for t in self.compiler.state_dict().values())
        preprocessing_bytes=int(self.encoder.state_bytes)
        task_bytes=leaf_bytes+root_bytes+preprocessing_bytes
        # Report reference-payload storage where available; no duplicate shared
        # weights enter per-task tensor accounting even for an embedded export.
        artifact_bytes=len(pickle.dumps(self._export_payload(embed_merger=self.checkpoint_path is None),protocol=5))
        return dict(leaf_tensor_bytes=leaf_bytes,root_tensor_bytes=root_bytes,
            preprocessing_bytes=preprocessing_bytes,retained_tensor_and_preprocessing_bytes=task_bytes,
            task_state_bytes=task_bytes,shared_merger_tensor_bytes=shared_bytes,
            task_plus_shared_merger_bytes=task_bytes+shared_bytes,n_leaves=len(self.leaves),
            artifact_bytes=artifact_bytes,artifact_embeds_merger=self.checkpoint_path is None,
            shared_merger_checkpoint_bytes=Path(self.checkpoint_path).stat().st_size if self.checkpoint_path else None)

    @classmethod
    def load(cls,path,device='cuda',*,merger_path=None,compiler_factory=None,
             expected_backbone_identity=None):
        with Path(path).open('rb') as handle:
            payload=pickle.load(handle)
        if payload.get('format')!=FORMAT:
            raise ValueError('Unsupported learned memory artifact format')
        if expected_backbone_identity is not None and payload['backbone_identity']!=expected_backbone_identity:
            raise ValueError('Shared prediction-backbone identity differs from the artifact')
        factory=compiler_factory
        if factory is None:
            if payload['compiler_kind']!='slot_compiler.SlotCompiler':
                raise ValueError('Pass compiler_factory explicitly for a custom compiler artifact')
            factory=SlotCompiler
        compiler=factory(**payload['compiler_config']).to(device)
        embedded=payload['merger_state_dict']
        selected_path=None
        if embedded is None:
            selected_path=Path(merger_path or payload['merger_checkpoint_path']).resolve()
            if _sha(selected_path)!=payload['merger_checkpoint_sha256']:
                raise ValueError('Shared merger checkpoint identity mismatch')
            checkpoint=torch.load(selected_path,map_location=device,weights_only=True)
            if checkpoint.get('config')!=payload['compiler_config']:
                raise ValueError('Shared merger checkpoint configuration mismatch')
            embedded=checkpoint['state_dict']
        floating=[t for t in embedded.values() if t.is_floating_point()]
        if floating:
            if any(t.dtype!=floating[0].dtype for t in floating):
                raise ValueError('Serialized compiler floating state has mixed dtypes')
            compiler=compiler.to(device=device,dtype=floating[0].dtype)
        compiler.load_state_dict(embedded,strict=True)
        if compiler_state_sha256(compiler)!=payload['merger_state_sha256']:
            raise ValueError('Embedded or referenced merger state identity mismatch')
        obj=cls(payload['encoder'],payload['n_classes'],compiler,payload['levels'],payload['merge_seed'],
            beta=payload['beta'],preserve_single_leaf=payload['preserve_single_leaf'],
            compiler_config=payload['compiler_config'],checkpoint_path=selected_path,
            backbone_identity=payload['backbone_identity'])
        # Embedded state remains usable without the original checkpoint file,
        # while its original file identity remains recorded as provenance.
        if selected_path is None:
            obj.merger_checkpoint_sha256=payload['merger_checkpoint_sha256']
        for leaf in payload['leaves']:
            if leaf.leaf_id in obj.leaves:
                raise ValueError('Duplicate serialized leaf identity')
            leaf.tokens=leaf.tokens.to(device);leaf.labels=leaf.labels.to(device)
            _leaf_tensors(leaf.leaf_id,leaf,n_classes=obj.n_classes,width=getattr(compiler,'d',None))
            if len(leaf.labels)!=max(obj.levels):
                raise ValueError('Serialized leaf has an invalid budget')
            obj.leaves[leaf.leaf_id]=leaf
        obj.rebuild()
        if (obj.root_lineage!=payload['root_initialization_lineage']
                or not torch.equal(obj.root_tokens.cpu(),payload['root_tokens'])
                or not torch.equal(obj.root_labels.cpu(),payload['root_labels'])):
            raise ValueError('Serialized root differs from surviving-leaf reconstruction')
        return obj
