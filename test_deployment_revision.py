"""CPU checks of fixed calibration and deletion/export invariants."""
import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import (
    CalibrationEncoder, DeploymentMemory, LeafMemory, ordered_stratified_indices,
)


class DeploymentTests(unittest.TestCase):
    def encoder(self):
        frame = pd.DataFrame({"a": [0., 1., 2., 3., 4., 100.],
                              "b": [1., 1., 1., 1., 1., 1.]})
        runtime = SimpleNamespace(max_features=4,
                                  model=SimpleNamespace(clip_sigma=4.))
        return CalibrationEncoder.fit(frame, runtime), frame

    def test_fixed_preprocessing_matches_context_statistics(self):
        from sklearn.preprocessing import StandardScaler
        from tabdpt.utils import clip_outliers, normalize_data
        encoder, calibration = self.encoder()
        probe = pd.DataFrame({"a": [-1e6, 1e6], "b": [1., 2.]})
        # The query cannot affect fitted state; independently applying the
        # library's normalization with calibration as stats region must agree.
        fit = encoder.frame_transformer.transform(calibration)
        query = encoder.frame_transformer.transform(probe)
        scaler = StandardScaler().fit(fit)
        combined = scaler.transform(np.concatenate([fit, query])).astype(np.float32)
        x = torch.nn.functional.pad(torch.from_numpy(combined), (0, 2))[:, None]
        x = clip_outliers(x, len(calibration), n_sigma=4.)
        x = normalize_data(x, len(calibration))
        x = clip_outliers(x, len(calibration), n_sigma=4.)
        expected = torch.nan_to_num(x[len(calibration):, 0]).numpy()
        np.testing.assert_allclose(encoder.normalized(probe), expected, atol=2e-5)
        np.testing.assert_array_equal(encoder.normalized(probe.iloc[:1]),
                                      encoder.normalized(probe)[:1])

    def test_nested_selection_is_unique_and_covers_classes(self):
        y = np.array([0]*80+[1]*15+[2]*5)
        full = ordered_stratified_indices(y, 64, 41)
        self.assertEqual(len(set(full)), 64)
        self.assertEqual(set(y[full[:3]]), {0, 1, 2})
        np.testing.assert_array_equal(full[:16], ordered_stratified_indices(y, 16, 41))

    def test_delete_and_reload_remove_all_deleted_leaf_dependence(self):
        encoder, _ = self.encoder()
        leaves = [LeafMemory(str(i), torch.arange(24).reshape(8, 3).float()+100*i,
                             torch.tensor([0., 1.]*4), 20, 100+i) for i in range(4)]
        memory = DeploymentMemory(encoder, 2, levels=(2, 4, 8), merge_seed=42)
        for leaf in leaves:
            memory.add(leaf)
        # Arbitrarily changing the to-be-deleted leaf cannot change the result
        # after deletion; compare to building solely from surviving leaves.
        memory.leaves["0"].tokens.fill_(1e8)
        memory.delete("0")
        clean = DeploymentMemory(encoder, 2, levels=(2, 4, 8), merge_seed=42)
        for leaf in reversed(leaves[1:]):
            clean.add(leaf)
        self.assertTrue(torch.equal(memory.root_tokens, clean.root_tokens))
        self.assertEqual(memory.root_lineage, clean.root_lineage)
        self.assertTrue(all(k != "0" for k, _ in memory.root_lineage))
        self.assertEqual(memory.state_accounting()["n_leaves"], 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"artifact.pkl"
            memory.export(path)
            loaded = DeploymentMemory.load(path, device="cpu")
            self.assertTrue(torch.equal(memory.root_tokens, loaded.root_tokens))
            self.assertNotIn("0", loaded.leaves)


class ResumeTests(unittest.TestCase):
    def test_resume_requires_all_finite_cells_and_both_export_files(self):
        from benchmark_deployment_revision import (
            validated_completed_conditions, append_audit_atomic, write_rows_atomic)
        args = SimpleNamespace(shards=4, levels=[128,256,512])
        rows=[]
        for step in range(5):
            event="arrival" if step<4 else "delete_batch0"
            for arm in ["compiled_tree","selected_rows","retained_data_recompile"]:
                rows.extend(dict(dataset="task",seed=41,order="iid",event=event,
                                 step=step,arm=arm,k=k,auc=.8) for k in args.levels)
            rows.append(dict(dataset="task",seed=41,order="iid",event=event,
                             step=step,arm="cached_full_context",k=0,auc=.9))
        audit=dict(dataset="task",seed=41,order="iid",condition_complete=True)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"artifacts").mkdir()
            artifact=root/"artifacts/task-iid-41.pkl"
            artifact.touch()
            probe=artifact.with_suffix(".probe.pkl")
            probe.touch()
            audit_path=root/"audit.jsonl"
            audit_path.write_text('{"interrupted":')
            append_audit_atomic(audit,audit_path)
            append_audit_atomic(audit,audit_path)
            self.assertEqual(len(audit_path.read_text().splitlines()),1)
            expected={("task",41,"iid")}
            self.assertEqual(validated_completed_conditions(rows,audit_path,root,args),expected)
            self.assertEqual(validated_completed_conditions(rows[:-1],audit_path,root,args),set())
            self.assertEqual(validated_completed_conditions(rows+[rows[0]],audit_path,root,args),set())
            broken=[dict(r) for r in rows]
            broken[0]["auc"]=float("nan")
            self.assertEqual(validated_completed_conditions(broken,audit_path,root,args),set())
            probe.unlink()
            self.assertEqual(validated_completed_conditions(rows,audit_path,root,args),set())
            csv_path=root/"results.csv"
            write_rows_atomic(rows[:2],csv_path)
            write_rows_atomic(rows,csv_path)
            self.assertEqual(len(pd.read_csv(csv_path)),50)
            self.assertFalse(csv_path.with_suffix(".csv.tmp").exists())


if __name__ == "__main__":
    unittest.main()
