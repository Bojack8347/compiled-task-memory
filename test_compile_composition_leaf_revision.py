"""CPU invariants for the one predeclared contingent leaf parameterization."""
import unittest

import numpy as np
import torch
from torch import nn

from compile_composition_leaf_revision import AnchoredLeafMap, compile_composition_leaf
from deployment_memory_revision import compile_leaf


class FrozenAffine(nn.Module):
    def forward(self,items,labels,types,initial,initial_labels):
        return 2*initial+.25


class ForbiddenCompiler(nn.Module):
    def forward(self,*args):
        raise AssertionError('beta0 must never call the compiler')


class ToyEncoder:
    def encode(self,frame,runtime):
        return torch.as_tensor(np.asarray(frame),dtype=torch.float32)


class ToyRuntime:
    device='cpu'
    _deployment_n_classes=2
    def forward_tokens(self,context,labels,queries,n_classes,enable_grad=False):
        with torch.set_grad_enabled(enable_grad):
            axis=(context*(2*labels-1)[:,None]).mean(0)
            score=queries@axis/context.shape[1]
            return torch.stack([score,-score],-1).log_softmax(-1)


class CompositionTests(unittest.TestCase):
    def test_initial_identity_and_changed_jacobian(self):
        z=torch.tensor([[.2,-.3],[.4,.5]],requires_grad=True)
        labels=torch.tensor([0,1])
        mapper=AnchoredLeafMap(FrozenAffine().eval(),.5)
        initial=mapper(z,labels)
        self.assertTrue(torch.equal(initial,z))
        self.assertTrue(mapper.initial_output_exact)
        initial.sum().backward()
        self.assertTrue(torch.equal(z.grad,torch.full_like(z,1.5)))
        self.assertFalse(mapper.anchor.requires_grad)
        self.assertIsNone(mapper.anchor.grad_fn)
        with torch.no_grad():z.add_(.2)
        self.assertTrue(torch.allclose(mapper(z,labels),z+.1,atol=1e-7))

    def test_anchor_is_local_and_immutable(self):
        compiler=FrozenAffine().eval()
        labels=torch.tensor([0,1])
        a=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
        b=torch.tensor([[5.,6.],[7.,8.]],requires_grad=True)
        first,second=AnchoredLeafMap(compiler,1.),AnchoredLeafMap(compiler,1.)
        first(a,labels);saved=first.anchor.clone()
        second(b,labels)
        with torch.no_grad():b.mul_(10)
        second(b,labels)
        self.assertTrue(torch.equal(first.anchor,saved))
        self.assertTrue(torch.equal(first(a,labels),a))

    def test_beta0_matches_original_local_optimization(self):
        rng=np.random.default_rng(7)
        frame=rng.normal(size=(72,4)).astype(np.float32)
        y=(frame[:,0]>0).astype(np.int64)
        runtime,encoder=ToyRuntime(),ToyEncoder()
        baseline,_=compile_leaf(runtime,encoder,frame,y,leaf_id='a',seed=41,steps=5)
        variant,stats=compile_composition_leaf(runtime,encoder,frame,y,
            compiler=ForbiddenCompiler().eval(),beta=0,leaf_id='a',seed=41,steps=5)
        self.assertTrue(torch.equal(baseline.tokens,variant.tokens))
        self.assertTrue(torch.equal(baseline.labels,variant.labels))
        self.assertEqual(stats['compiler_forward_calls'],0)
        self.assertEqual(stats['ephemeral_anchor_bytes'],0)
        self.assertEqual(stats['trainable_slot_values'],stats['stored_slot_values'])

    def test_actual_compiler_stays_frozen_and_final_values_detach(self):
        from slot_compiler import SlotCompiler
        torch.manual_seed(9)
        compiler=SlotCompiler(d=8,heads=2,ff=16,layers=1,max_classes=4).eval()
        with torch.no_grad():
            compiler.blocks[0].cross_attn.out_proj.weight.normal_(std=.05)
        compiler.requires_grad_(False)
        before={k:v.clone() for k,v in compiler.state_dict().items()}
        z=nn.Parameter(torch.randn(512,8))
        labels=torch.tensor([1,2,3,1]*128)
        mapper=AnchoredLeafMap(compiler,.5)
        first=mapper(z,labels)
        self.assertTrue(torch.equal(first,z))
        first.square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()),0)
        with torch.no_grad():z.add_(-.01*z.grad)
        final=mapper(z,labels).detach()
        saved=final.clone()
        with torch.no_grad():
            z.add_(100)
            mapper.anchor.add_(100)
        self.assertTrue(torch.equal(final,saved))
        self.assertFalse(final.requires_grad)
        self.assertIsNone(final.grad_fn)
        self.assertTrue(all(torch.equal(before[k],v) for k,v in compiler.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in compiler.parameters()))
        self.assertTrue(all(not m.training for m in compiler.modules()))

    def test_rejects_trainable_shared_weights_or_nograd_anchor(self):
        with self.assertRaises(ValueError):AnchoredLeafMap(nn.Linear(2,2).eval(),1.)
        mapper=AnchoredLeafMap(FrozenAffine().eval(),1.)
        with self.assertRaises(ValueError):mapper(torch.ones(2,2),torch.tensor([0,1]))


if __name__=='__main__':
    unittest.main()
