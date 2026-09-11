"""CPU-only fixtures for artifact/probe provenance and exact verifier grids."""
from __future__ import annotations

import hashlib
import itertools
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import DeploymentMemory
from learned_deployment_memory_bf16_revision import (
    BF16LearnedDeploymentMemory as LearnedDeploymentMemory, MERGER_PRECISION,
)
from test_learned_deployment_memory_revision import DummyCompiler,DummyEncoder,DummyRuntime,dummy_config,leaves
from verify_learned_merge_revision import (
    ARMS,DATASETS,ROOT,STATES,audit_inputs,atomic_json,condition_key,sha,verify_artifact,write_completion,
)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def fixture(root):
    root=Path(root);output=root/'pilot';source=root/'source';training=root/'training'
    for p in [output/'conditions',output/'artifacts',output/'probabilities',source/'conditions',source/'artifacts',training]:p.mkdir(parents=True,exist_ok=True)
    names=sorted(DATASETS);name=names[0];key=condition_key(name,41,'iid')
    backbone=root/'tabdpt1_2.safetensors';backbone.write_bytes(b'CPU fixture backbone identity')
    compiler=DummyCompiler();compiler.eval()
    checkpoint=training/'selected.pt'
    torch.save({'config':dummy_config(),'state_dict':compiler.state_dict()},checkpoint)
    selection={'checkpoint_sha256':sha(checkpoint),'beta':.5,'protocol_id':'synthetic-test'}
    write_json(training/'selection.json',selection)
    write_json(training/'training_protocol.json',{'protocol_id':'synthetic-test','config':{'smoke':True},'source_sha256':{}})
    write_json(training/'training_completion.json',{'complete':True,'selected_checkpoint_sha256':sha(checkpoint)})
    source_protocol={'protocol_id':'source-test','smoke':False,'datasets':names,'seeds':[41,42,43],'orders':['iid','classsorted']}
    write_json(source/'protocol.json',source_protocol)
    write_json(source/'summary.json',{'protocol_id':'source-test','protocol_complete':True,'fresh_process_verification_complete':True,'observed_conditions':48,'observed_rows':240})
    source_checks=[{'condition_key':condition_key(d,s,o),'protocol_id':'source-test','passed':True}
        for d,s,o in itertools.product(names,[41,42,43],['iid','classsorted'])]
    (source/'fresh_process_verification.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in source_checks))
    (source/'results.csv').write_text('fixture\n0\n')
    source_memory=DeploymentMemory(DummyEncoder(),3,merge_seed=42)
    original=leaves(k=512)
    for i,leaf in enumerate(original):leaf.leaf_id=f'batch-{i}'
    source_memory.leaves={leaf.leaf_id:leaf for leaf in original};source_memory.rebuild()
    source_path=source/'artifacts'/f'{key}.pkl';source_memory.export(source_path)
    source_fingerprints={k:v.fingerprint() for k,v in source_memory.leaves.items()}
    source_condition={'condition_key':key,'protocol_id':'source-test','condition_complete':True,
        'leaves':[{'leaf_id':k,'leaf_fingerprint':v} for k,v in source_fingerprints.items()]}
    source_condition_path=source/'conditions'/f'{key}.json';write_json(source_condition_path,source_condition)
    protocol={'version':'synthetic_selected_flat_learned_merger_pilot_v1','smoke':True,
        'datasets':[name],'seeds':[41],'orders':['iid'],'states':list(STATES),'arms':list(ARMS),
        'primary_k':512,'expected_conditions':1,'expected_rows':14,'beta':.5,
        'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
        'legacy_checkpoint':str(checkpoint),'legacy_checkpoint_sha256':sha(checkpoint),
        'backbone_sha256':sha(backbone),'checkpoint_manifest':{'checkpoints':[{'workspace_path':str(backbone),'sha256':sha(backbone)}],'library_sources':{}},
        'selection':str(training/'selection.json'),'selection_sha256':sha(training/'selection.json'),'selection_record':selection,
        'synthetic_training_protocol_sha256':sha(training/'training_protocol.json'),
        'synthetic_training_completion_sha256':sha(training/'training_completion.json'),
        'merger_precision':MERGER_PRECISION,'source_protocol':source_protocol,
        'source_sha256':{'learned_deployment_memory_bf16_revision.py':sha(ROOT/'learned_deployment_memory_bf16_revision.py')},'source_csv_sha256':sha(source/'results.csv'),
        'source_evidence_sha256':{n:sha(source/n) for n in ['protocol.json','summary.json','fresh_process_verification.jsonl']},
        'input_artifacts':{key:sha(source_path)},'input_condition_manifests':{key:sha(source_condition_path)}}
    protocol['protocol_id']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    write_json(output/'protocol.json',protocol)
    rows=[];checks=[];runtime=DummyRuntime();frame=pd.DataFrame(np.ones((32,3),dtype=np.float32))
    for state in STATES:
        ids=[f'batch-{i}' for i in range(0 if state=='fourth_arrival' else 1,4)]
        memory=LearnedDeploymentMemory(DummyEncoder(),3,compiler,merge_seed=42,beta=.5,
            compiler_config=dummy_config(),checkpoint_path=checkpoint,backbone_identity=sha(backbone))
        memory.leaves={k:source_memory.leaves[k] for k in ids};memory.rebuild()
        artifact=output/'artifacts'/f'{key}--{state}.pkl';memory.export(artifact)
        probe={k:memory.predict(frame,runtime,k).cpu().numpy() for k in memory.levels}
        with artifact.with_suffix('.probe.pkl').open('wb') as handle:
            pickle.dump({'raw_test_frame':frame,'expected_log_probs':probe,'state':state,'expected_leaf_ids':ids},handle,protocol=5)
        checks.append({'state':state,'artifact':str(artifact),'artifact_sha256':sha(artifact),
            'probe_sha256':sha(artifact.with_suffix('.probe.pkl')),'expected_leaf_ids':ids,
            'leaf_fingerprints':{k:source_fingerprints[k] for k in ids},
            'fresh_survivor_reconstruction_exact':True,'blend_zero_identity_exact':True,'leaves_unchanged':True})
        for arm in ARMS:
            rows.append({'dataset':name,'fold':0,'seed':41,'order':'iid','state':state,'arm':arm,
                'protocol_id':protocol['protocol_id'],'auc':.7,'accuracy':.6,'log_loss':.8,'n_test':32,'n_classes':3})
    record={'condition_key':key,'dataset':name,'seed':41,'order':'iid','protocol_id':protocol['protocol_id'],
        'complete':True,'rows':rows,'checks':checks,'source_artifact':str(source_path),'source_artifact_sha256':sha(source_path),
        'source_condition':str(source_condition_path),'source_condition_sha256':sha(source_condition_path),'source_leaf_fingerprints':source_fingerprints}
    condition_path=output/'conditions'/f'{key}.json';write_json(condition_path,record)
    pd.DataFrame(rows).to_csv(output/'results.csv',index=False)
    write_json(output/'completion.json',{'status':'complete','protocol_id':protocol['protocol_id'],'conditions':1,'rows':14,'errors':0,'results_sha256':sha(output/'results.csv')})
    return output,protocol,record


class LearnedVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_fresh_process_blocks_dataset_apis_and_raw_cache_access(self):
        code="""from pathlib import Path
from verify_learned_merge_revision import block_dataset_loaders,ROOT
import sklearn.datasets
block_dataset_loaders()
checks=0
for call in [lambda:sklearn.datasets.load_iris(),lambda:(ROOT/'.cache/openml/not-a-real-file').read_bytes()]:
    try:call()
    except RuntimeError:checks+=1
assert checks==2
print('blocked')
"""
        result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True,capture_output=True,text=True)
        self.assertEqual(result.stdout.strip(),'blocked')

    def test_complete_smoke_and_all_three_prefixes_in_both_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,protocol,condition=fixture(tmp)
            audited=audit_inputs(output)
            self.assertEqual(len(audited['conditions']),1)
            records=[verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler) for check in condition['checks']]
            self.assertTrue(all(r['passed'] for r in records))
            self.assertTrue(all(r['merger_precision']==MERGER_PRECISION for r in records))
            self.assertTrue(all(r['max_logprob_error']==0 for r in records))
            self.assertFalse(records[0]['deleted_batch0_absent'])
            self.assertTrue(records[1]['deleted_batch0_absent'])
            self.assertEqual(records[1]['source_leaf_ids'],['batch-0','batch-1','batch-2','batch-3'])
            self.assertEqual(set(records[0]['prefix_errors']),{'128','256','512'})
            verification={'protocol_id':protocol['protocol_id'],'datasets':protocol['datasets'],'seeds':[41],'orders':['iid'],
                'smoke':True,'merger_precision':MERGER_PRECISION,'experiment_protocol_sha256':sha(output/'protocol.json'),'results_sha256':sha(output/'results.csv')}
            write_json(output/'fresh_process_protocol.json',verification)
            complete=write_completion(output,records,verification)
            self.assertTrue(complete['all_passed'])
            self.assertEqual(complete['verified_artifacts'],2)
            duplicate=write_completion(output,[records[0],records[0]],verification)
            self.assertFalse(duplicate['all_passed'])
            self.assertFalse(duplicate['exact_condition_state_grid'])

    def test_modified_probe_and_extra_artifact_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,protocol,condition=fixture(tmp)
            path=Path(condition['checks'][0]['artifact']).with_suffix('.probe.pkl')
            original=path.read_bytes();path.write_bytes(original+b'changed')
            with self.assertRaises(ValueError):audit_inputs(output)
            path.write_bytes(original)
            extra=output/'artifacts/unexpected.pkl';extra.write_bytes(b'bad')
            with self.assertRaises(ValueError):audit_inputs(output)

    def test_missing_or_duplicate_result_cells_do_not_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            output,_,_=fixture(tmp)
            frame=pd.read_csv(output/'results.csv')
            frame=pd.concat([frame.iloc[:-1],frame.iloc[:1]],ignore_index=True)
            frame.to_csv(output/'results.csv',index=False)
            completion=json.loads((output/'completion.json').read_text());completion['results_sha256']=sha(output/'results.csv')
            write_json(output/'completion.json',completion)
            with self.assertRaises(ValueError):audit_inputs(output)

    def test_retained_leaf_fingerprint_and_nonfinite_probes_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,protocol,condition=fixture(tmp)
            check=condition['checks'][1]
            artifact=Path(check['artifact'])
            original=artifact.read_bytes();payload=pickle.loads(original)
            payload['leaves'][0].tokens[0,0]+=1
            artifact.write_bytes(pickle.dumps(payload,protocol=5));check['artifact_sha256']=sha(artifact)
            with self.assertRaises(ValueError):verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler)
            artifact.write_bytes(original);check['artifact_sha256']=sha(artifact)
            probe_path=artifact.with_suffix('.probe.pkl');probe=pickle.loads(probe_path.read_bytes())
            probe['expected_log_probs'][128][0,0]=np.nan
            probe_path.write_bytes(pickle.dumps(probe,protocol=5));check['probe_sha256']=sha(probe_path)
            with self.assertRaises(ValueError):verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler)

    def test_removed_leaf_cannot_reappear_and_tolerance_cannot_expand(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,protocol,condition=fixture(tmp)
            check=condition['checks'][1]
            artifact=Path(check['artifact']);payload=pickle.loads(artifact.read_bytes())
            source=pickle.loads(Path(condition['source_artifact']).read_bytes())
            payload['leaves'].append(next(l for l in source['leaves'] if l.leaf_id=='batch-0'))
            artifact.write_bytes(pickle.dumps(payload,protocol=5));check['artifact_sha256']=sha(artifact)
            with self.assertRaises(ValueError):verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler)
            with self.assertRaises(ValueError):verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler,tolerance=.01)


if __name__=='__main__':unittest.main()
