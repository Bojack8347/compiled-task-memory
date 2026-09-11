"""CPU checks for synthetic-only merger episode boundaries and target objective."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from learned_merge_training_revision import episode_spec, generate_raw_episode, objective
from deployment_memory_revision import CalibrationEncoder


class SyntheticMergerTests(unittest.TestCase):
    def test_spec_grid_is_disjoint_and_balanced(self):
        train=[episode_spec('train',i) for i in range(64)]
        val=[episode_spec('validation',i) for i in range(16)]
        self.assertFalse({r['seed'] for r in train}&{r['seed'] for r in val})
        for records,count in [(train,16),(val,4)]:
            for order in ['iid','classsorted']:
                for shards in [2,4]:
                    self.assertEqual(sum(r['order']==order and r['n_shards']==shards for r in records),count)

    def test_raw_splits_classes_and_replay(self):
        for index in range(4):
            spec=episode_spec('train',index)
            a,y,cal,shards,query,meta=generate_raw_episode(spec)
            a2,y2,cal2,shards2,query2,meta2=generate_raw_episode(spec)
            self.assertEqual(meta,meta2)
            self.assertTrue(np.array_equal(y,y2))
            self.assertTrue(a.equals(a2))
            self.assertEqual(len(cal),512)
            self.assertEqual(sum(map(len,shards)),3072)
            self.assertEqual(len(query),256)
            self.assertTrue(np.array_equal(np.unique(y[cal]),np.arange(meta['n_classes'])))
            self.assertFalse(set(cal)&set(query))
            self.assertFalse(set(cal)&set(np.concatenate(shards)))
            self.assertFalse(set(query)&set(np.concatenate(shards)))
            if spec['order']=='classsorted':
                self.assertTrue(any(len(np.unique(y[s])) < meta['n_classes'] for s in shards))
                self.assertTrue(any(y[s].min()>0 for s in shards))

    def test_query_and_future_rows_cannot_fit_calibration(self):
        frame,y,cal,shards,query,meta=generate_raw_episode(episode_spec('train',3))
        runtime=SimpleNamespace(max_features=128,model=SimpleNamespace(clip_sigma=8))
        encoder=CalibrationEncoder.fit(frame.iloc[cal],runtime)
        changed=frame.copy(deep=True)
        numeric=changed.select_dtypes(include='number').columns
        changed.loc[query,numeric]=1e8
        changed.loc[shards[-1],numeric]=-1e8
        other=CalibrationEncoder.fit(changed.iloc[cal],runtime)
        for name in ['scaler_mean','scaler_scale','first_lower','first_upper','norm_mean','norm_scale','last_lower','last_upper']:
            self.assertTrue(np.array_equal(getattr(encoder,name),getattr(other,name)),name)
        self.assertTrue(np.array_equal(encoder.normalized(frame.iloc[shards[0]]),other.normalized(frame.iloc[shards[0]])))

    def test_objective_matches_ce_plus_teacher_kl(self):
        logits=torch.tensor([[.3,-.2,.8],[-.3,.6,.1]],requires_grad=True)
        lp=logits.log_softmax(-1)
        teacher=torch.tensor([[.2,.5,.3],[.4,.2,.4]]).log()
        labels=torch.tensor([2,1])
        loss,ce,kl=objective(lp,labels,teacher)
        expected=torch.nn.functional.cross_entropy(logits,labels)+torch.nn.functional.kl_div(lp,teacher.exp(),reduction='batchmean')
        self.assertTrue(torch.allclose(loss,expected,atol=1e-7))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()),0)


if __name__=='__main__':
    unittest.main()
