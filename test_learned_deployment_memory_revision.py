"""CPU invariants for a learned union root and its frozen serving artifact."""
from __future__ import annotations

import copy
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deployment_memory_revision import DeploymentMemory,LeafMemory
from learned_deployment_memory_revision import (
    LearnedDeploymentMemory,compiler_state_sha256,functional_merge,
)
from slot_compiler import SlotCompiler,save_compiler


class DummyCompiler(nn.Module):
    def __init__(self,d=3,max_classes=4,dropout=.7):
        super().__init__()
        self.d=d
        self.gain=nn.Parameter(torch.tensor(.2))
        self.class_embed=nn.Embedding(max_classes,d)
        with torch.no_grad():
            self.class_embed.weight.copy_(torch.arange(max_classes*d).reshape(max_classes,d)*.01)
        self.dropout=nn.Dropout(dropout)
        self.calls=[]

    def forward(self,items,labels,types,initial,initial_labels):
        assert labels.dtype==initial_labels.dtype==types.dtype==torch.long
        assert bool((types==1).all())
        self.calls.append((self.training,torch.is_grad_enabled()))
        correction=self.dropout(items.mean(0)[None]+self.class_embed(initial_labels))
        return initial+self.gain*correction


@dataclass
class DummyEncoder:
    offset: float=1.

    @property
    def state_bytes(self):
        return len(pickle.dumps(self,protocol=5))

    def encode(self,frame,runtime):
        return torch.as_tensor(np.asarray(frame),device=runtime.device,dtype=torch.float32)+self.offset


class DummyRuntime:
    def __init__(self):
        self.device='cpu'
        self.model=nn.Dropout(.8)
        self.grad_modes=[]

    def forward_tokens(self,context,labels,queries,n_classes):
        self.grad_modes.append(torch.is_grad_enabled())
        score=(self.model(queries)*context.mean(0)).sum(1)
        return torch.stack([score*(c+1)*.01 for c in range(n_classes)],1).log_softmax(-1)


def leaves(k=8,d=3):
    return [LeafMemory(str(i),torch.arange(k*d).reshape(k,d).float()*.01+i,
        torch.full((k,),float(i%3)),20,100+i) for i in range(4)]


def dummy_config():
    return dict(d=3,max_classes=4,dropout=.7)


class LearnedMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def memory(self,compiler=None,**kwargs):
        return LearnedDeploymentMemory(DummyEncoder(),3,compiler or DummyCompiler(),levels=(2,4,8),
            merge_seed=42,compiler_config=dummy_config(),**kwargs)

    def test_beta_zero_matches_existing_root_and_single_leaf_preserves_order(self):
        compiler=DummyCompiler()
        for count in [1,2,4]:
            current=DeploymentMemory(DummyEncoder(),3,levels=(2,4,8),merge_seed=42)
            current.leaves={l.leaf_id:l for l in reversed(leaves()[:count])};current.rebuild()
            tokens,labels,lineage=functional_merge(compiler,current.leaves,k=8,seed=42,beta=0,n_classes=3)
            self.assertTrue(torch.equal(tokens,current.root_tokens))
            self.assertTrue(torch.equal(labels,current.root_labels))
            self.assertEqual(lineage,current.root_lineage)
        self.assertEqual(compiler.calls,[])
        leaf=leaves()[0]
        for beta in [.25,.5,1.]:
            tokens,labels,_=functional_merge(compiler,{'0':leaf},k=8,beta=beta,n_classes=3)
            self.assertTrue(torch.equal(tokens,leaf.tokens))
            self.assertTrue(torch.equal(labels,leaf.labels))
        self.assertEqual(compiler.calls,[])

    def test_functional_merge_trains_compiler_without_mutating_leaf_values(self):
        compiler=DummyCompiler(dropout=0.)
        source={leaf.leaf_id:leaf for leaf in leaves()}
        before={key:leaf.fingerprint() for key,leaf in source.items()}
        output,labels,lineage=functional_merge(compiler,source,k=8,beta=.5,n_classes=3)
        output.square().mean().backward()
        self.assertIsNotNone(compiler.gain.grad)
        self.assertGreater(float(compiler.gain.grad.abs()),0)
        self.assertEqual(before,{key:leaf.fingerprint() for key,leaf in source.items()})
        self.assertTrue(all(leaf.tokens.grad is None for leaf in source.values()))
        self.assertTrue(compiler.training)
        self.assertTrue(compiler.calls[-1][1])
        self.assertEqual(set(labels[:3].tolist()),{0.,1.,2.})
        self.assertEqual(len(lineage),8)

    def test_frozen_rebuild_prefixes_and_prediction_do_not_use_dropout_or_gradients(self):
        compiler=DummyCompiler()
        before=compiler_state_sha256(compiler)
        memory=self.memory(compiler)
        for leaf in leaves():memory.add(leaf)
        expected=memory.root_tokens.clone()
        memory.compiler.train()
        memory.rebuild()
        self.assertTrue(torch.equal(expected,memory.root_tokens))
        self.assertFalse(memory.compiler.training)
        self.assertTrue(all(not p.requires_grad for p in memory.compiler.parameters()))
        self.assertEqual(compiler_state_sha256(memory.compiler),before)
        self.assertTrue(compiler.training)
        self.assertTrue(all(p.requires_grad for p in compiler.parameters()))
        self.assertTrue(all(mode==(False,False) for mode in memory.compiler.calls))
        for k in [2,4,8]:
            self.assertTrue(torch.equal(memory.context(k)[0],expected[:k]))
        runtime=DummyRuntime();query=np.ones((5,3),dtype=np.float32)
        first=memory.predict(query,runtime,8)
        second=memory.predict(query,runtime,8)
        self.assertTrue(torch.equal(first,second))
        self.assertFalse(first.requires_grad)
        self.assertEqual(runtime.grad_modes,[False,False])
        self.assertFalse(runtime.model.training)

    def test_deletion_uses_only_survivors_and_canonical_order(self):
        source=leaves();memory=self.memory()
        for leaf in source:memory.add(leaf)
        fingerprints={key:leaf.fingerprint() for key,leaf in memory.leaves.items()}
        memory.root_tokens.fill_(1e8)
        memory.leaves['0'].tokens.fill_(-1e8)
        memory.delete('0')
        fresh=self.memory()
        for leaf in reversed(source[1:]):fresh.add(leaf)
        self.assertTrue(torch.equal(memory.root_tokens,fresh.root_tokens))
        self.assertTrue(torch.equal(memory.root_labels,fresh.root_labels))
        self.assertEqual(memory.root_lineage,fresh.root_lineage)
        self.assertTrue(all(key!='0' for key,_ in memory.root_lineage))
        for key,leaf in memory.leaves.items():self.assertEqual(leaf.fingerprint(),fingerprints[key])
        while len(memory.leaves)>1:memory.delete(next(iter(memory.leaves)))
        before=memory.root_tokens.clone()
        with self.assertRaises(ValueError):memory.delete(next(iter(memory.leaves)))
        self.assertTrue(torch.equal(before,memory.root_tokens))

    def test_owned_leaves_and_encoder_are_isolated_from_caller(self):
        encoder=DummyEncoder();compiler=DummyCompiler()
        memory=LearnedDeploymentMemory(encoder,3,compiler,levels=(2,4,8),compiler_config=dummy_config())
        leaf=leaves()[0];memory.add(leaf)
        expected=memory.root_tokens.clone()
        leaf.tokens.fill_(999);encoder.offset=999
        memory.rebuild()
        self.assertTrue(torch.equal(expected,memory.root_tokens))
        self.assertEqual(memory.encoder.offset,1.)

    def test_labels_and_dtype_validation_with_missing_class_leaves(self):
        compiler=DummyCompiler().double()
        source={leaf.leaf_id:leaf for leaf in leaves()[:2]}
        out,labels,_=functional_merge(compiler,source,k=8,n_classes=3)
        self.assertEqual(out.dtype,torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(set(labels.tolist()),{0.,1.})
        for bad in [-1.,.5,3.,float('nan')]:
            broken=copy.deepcopy(source);broken['0'].labels[0]=bad
            with self.assertRaises(ValueError):functional_merge(compiler,broken,k=8,n_classes=3)
        with self.assertRaises(ValueError):functional_merge(compiler,source,k=8,beta=float('nan'))
        with self.assertRaises(ValueError):functional_merge(compiler,source,k=50)
        with self.assertRaises(ValueError):functional_merge(compiler,{0:leaves()[0]},k=8)

    def test_reference_export_hashes_state_accounting_and_fresh_process_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);checkpoint=root/'shared.pt'
            compiler=DummyCompiler()
            torch.save({'config':dummy_config(),'state_dict':compiler.state_dict()},checkpoint)
            memory=self.memory(compiler,checkpoint_path=checkpoint,backbone_identity={'sha256':'backbone'})
            for leaf in leaves()[1:]:memory.add(leaf)
            artifact=root/'memory.pkl';memory.export(artifact)
            with artifact.open('rb') as handle:payload=pickle.load(handle)
            self.assertIsNone(payload['merger_state_dict'])
            self.assertEqual(payload['root_initialization_lineage'],memory.root_lineage)
            self.assertIn('initialization only',payload['lineage_semantics'])
            state=memory.state_accounting()
            self.assertEqual(state['artifact_bytes'],artifact.stat().st_size)
            self.assertEqual(state['task_plus_shared_merger_bytes'],state['task_state_bytes']+state['shared_merger_tensor_bytes'])
            loaded=LearnedDeploymentMemory.load(artifact,device='cpu',compiler_factory=DummyCompiler,
                                               expected_backbone_identity={'sha256':'backbone'})
            self.assertTrue(torch.equal(memory.root_tokens,loaded.root_tokens))
            query=np.ones((3,3),dtype=np.float32)
            self.assertTrue(torch.equal(memory.predict(query,DummyRuntime(),8),loaded.predict(query,DummyRuntime(),8)))
            code="""import sys,torch
from learned_deployment_memory_revision import LearnedDeploymentMemory
from test_learned_deployment_memory_revision import DummyCompiler
m=LearnedDeploymentMemory.load(sys.argv[1],device='cpu',compiler_factory=DummyCompiler)
torch.save({'tokens':m.root_tokens,'labels':m.root_labels},sys.argv[2])
"""
            result=subprocess.run([sys.executable,'-c',code,str(artifact),str(root/'fresh.pt')],check=True,capture_output=True,text=True)
            fresh=torch.load(root/'fresh.pt',weights_only=True)
            self.assertTrue(torch.equal(fresh['tokens'],memory.root_tokens))
            self.assertTrue(torch.equal(fresh['labels'],memory.root_labels))
            with self.assertRaises(ValueError):
                LearnedDeploymentMemory.load(artifact,device='cpu',compiler_factory=DummyCompiler,expected_backbone_identity='wrong')
            with checkpoint.open('ab') as handle:handle.write(b'changed')
            with self.assertRaises(ValueError):LearnedDeploymentMemory.load(artifact,device='cpu',compiler_factory=DummyCompiler)

    def test_embedded_real_slotcompiler_roundtrip_and_tampered_root_rejected(self):
        compiler=SlotCompiler(d=4,heads=2,ff=8,layers=1,max_classes=4).double()
        memory=LearnedDeploymentMemory(DummyEncoder(),3,compiler,levels=(2,4,8))
        for leaf in leaves(d=4):memory.add(leaf)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'embedded.pkl'
            with self.assertRaises(ValueError):memory.export(path)
            memory.export(path,embed_merger=True)
            loaded=LearnedDeploymentMemory.load(path,device='cpu')
            self.assertTrue(torch.equal(memory.root_tokens,loaded.root_tokens))
            self.assertEqual(next(loaded.compiler.parameters()).dtype,torch.float64)
            with path.open('rb') as handle:payload=pickle.load(handle)
            payload['root_labels'][0]=99
            with path.open('wb') as handle:pickle.dump(payload,handle)
            with self.assertRaises(ValueError):LearnedDeploymentMemory.load(path,device='cpu')


if __name__=='__main__':unittest.main()
