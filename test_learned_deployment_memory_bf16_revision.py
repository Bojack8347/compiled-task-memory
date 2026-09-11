"""CPU checks for the isolated CUDA-BF16 root policy and artifact marker."""
from __future__ import annotations

import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from learned_deployment_memory_revision import LearnedDeploymentMemory, compiler_state_sha256
from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory, MERGER_PRECISION
from slot_compiler import SlotCompiler
from test_learned_deployment_memory_revision import (
    DummyCompiler, DummyEncoder, DummyRuntime, dummy_config, leaves,
)


class PrecisionEncoder(DummyEncoder):
    def encode(self, frame, runtime):
        runtime.observed_precision.append(('encode', torch.is_autocast_enabled('cpu')))
        return super().encode(frame, runtime)


class PrecisionRuntime(DummyRuntime):
    def __init__(self):
        super().__init__()
        self.observed_precision = []

    def forward_tokens(self, *args):
        self.observed_precision.append(('predict', torch.is_autocast_enabled('cpu')))
        return super().forward_tokens(*args)


class BF16MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cpu_policy_matches_full_precision_and_restores_callers_context(self):
        torch.manual_seed(27)
        compiler = SlotCompiler(d=4, heads=2, ff=8, layers=1, max_classes=4)
        ordinary = LearnedDeploymentMemory(DummyEncoder(), 3, compiler, levels=(2,4,8))
        corrected = BF16LearnedDeploymentMemory(DummyEncoder(), 3, compiler, levels=(2,4,8))
        for memory in [ordinary, corrected]:
            memory.leaves = {leaf.leaf_id:leaf for leaf in leaves(d=4)}
        ordinary.rebuild()
        before = compiler_state_sha256(corrected.compiler)
        observed = []
        handle = corrected.compiler.register_forward_pre_hook(
            lambda module,args: observed.append((torch.is_autocast_enabled('cpu'), torch.is_grad_enabled(), module.training)))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            corrected.rebuild()
            self.assertTrue(torch.is_autocast_enabled('cpu'))
        handle.remove()
        self.assertEqual(observed, [(False, False, False)])
        self.assertFalse(torch.is_autocast_enabled('cpu'))
        self.assertTrue(torch.equal(corrected.root_tokens, ordinary.root_tokens))
        self.assertTrue(torch.equal(corrected.root_labels, ordinary.root_labels))
        self.assertEqual(corrected.root_tokens.dtype, torch.float32)
        self.assertEqual(before, compiler_state_sha256(corrected.compiler))
        self.assertFalse(corrected.root_tokens.requires_grad)

    def test_policy_does_not_wrap_query_encoding_or_prediction(self):
        memory = BF16LearnedDeploymentMemory(PrecisionEncoder(), 3, DummyCompiler(),
            levels=(2,4,8), compiler_config=dummy_config())
        memory.leaves = {leaf.leaf_id:leaf for leaf in leaves()}; memory.rebuild()
        runtime = PrecisionRuntime()
        query = np.ones((3,3), dtype=np.float32)
        memory.predict(query, runtime, 8)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            memory.predict(query, runtime, 8)
        self.assertEqual(runtime.observed_precision,
                         [('encode',False),('predict',False),('encode',True),('predict',True)])

    def test_reference_marker_reload_fresh_process_and_incompatible_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); checkpoint = directory/'shared.pt'
            compiler = DummyCompiler()
            torch.save({'config':dummy_config(),'state_dict':compiler.state_dict()}, checkpoint)
            memory = BF16LearnedDeploymentMemory(DummyEncoder(),3,compiler,levels=(2,4,8),
                compiler_config=dummy_config(),checkpoint_path=checkpoint)
            memory.leaves = {leaf.leaf_id:leaf for leaf in leaves()}; memory.rebuild()
            artifact = directory/'memory.pkl'; memory.export(artifact)
            payload = pickle.loads(artifact.read_bytes())
            self.assertEqual(payload['merger_precision'],MERGER_PRECISION)
            self.assertIsNone(payload['merger_state_dict'])
            self.assertEqual(memory.state_accounting()['artifact_bytes'],artifact.stat().st_size)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                loaded = BF16LearnedDeploymentMemory.load(artifact,device='cpu',compiler_factory=DummyCompiler)
            self.assertIsInstance(loaded,BF16LearnedDeploymentMemory)
            self.assertTrue(torch.equal(loaded.root_tokens,memory.root_tokens))
            code = """import sys,torch
from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory,MERGER_PRECISION
from test_learned_deployment_memory_revision import DummyCompiler
memory=BF16LearnedDeploymentMemory.load(sys.argv[1],device='cpu',compiler_factory=DummyCompiler)
assert memory.merger_precision==MERGER_PRECISION
torch.save(memory.root_tokens,sys.argv[2])
"""
            subprocess.run([sys.executable,'-c',code,str(artifact),str(directory/'fresh.pt')],
                           check=True,capture_output=True,text=True)
            self.assertTrue(torch.equal(torch.load(directory/'fresh.pt',weights_only=True),memory.root_tokens))
            for marker in [None,'legacy-fp32']:
                changed=dict(payload)
                if marker is None:del changed['merger_precision']
                else:changed['merger_precision']=marker
                artifact.write_bytes(pickle.dumps(changed,protocol=5))
                with self.assertRaisesRegex(ValueError,'precision'):
                    BF16LearnedDeploymentMemory.load(artifact,device='cpu',compiler_factory=DummyCompiler)

    def test_embedded_deletion_survivors_and_zero_blend(self):
        compiler = SlotCompiler(d=4,heads=2,ff=8,layers=1,max_classes=4)
        memory = BF16LearnedDeploymentMemory(DummyEncoder(),3,compiler,levels=(2,4,8))
        for leaf in leaves(d=4):memory.add(leaf)
        fingerprints = {k:l.fingerprint() for k,l in memory.leaves.items()}
        memory.delete('0')
        fresh = BF16LearnedDeploymentMemory(DummyEncoder(),3,compiler,levels=(2,4,8))
        fresh.leaves = dict(reversed(list(memory.leaves.items()))); fresh.rebuild()
        self.assertTrue(torch.equal(memory.root_tokens,fresh.root_tokens))
        self.assertEqual({k:l.fingerprint() for k,l in memory.leaves.items()},
                         {k:v for k,v in fingerprints.items() if k!='0'})
        with tempfile.TemporaryDirectory() as temporary:
            artifact=Path(temporary)/'embedded.pkl';memory.export(artifact,embed_merger=True)
            loaded=BF16LearnedDeploymentMemory.load(artifact,device='cpu')
            self.assertTrue(torch.equal(memory.root_tokens,loaded.root_tokens))
        memory.beta=0;fresh.beta=0
        with torch.autocast('cpu',dtype=torch.bfloat16):memory.rebuild()
        fresh.rebuild()
        baseline=LearnedDeploymentMemory(DummyEncoder(),3,compiler,levels=(2,4,8),beta=0)
        baseline.leaves=memory.leaves;baseline.rebuild()
        self.assertTrue(torch.equal(memory.root_tokens,baseline.root_tokens))
        self.assertTrue(torch.equal(memory.root_tokens,fresh.root_tokens))


if __name__=='__main__':unittest.main()
