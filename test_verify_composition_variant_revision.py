"""CPU fixtures for the composition artifact verifier; never initialize a GPU."""
from __future__ import annotations

import copy
import unittest

import torch

from test_learned_deployment_memory_revision import leaves
from verify_composition_variant_revision import validate_paired_leaves


def leaf_pair():
    ordinary=leaves(k=512)
    for i,leaf in enumerate(ordinary):leaf.leaf_id=f'batch-{i}'
    mapped=copy.deepcopy(ordinary)
    for leaf in mapped:leaf.tokens=leaf.tokens+.01
    return {l.leaf_id:l for l in ordinary},{l.leaf_id:l for l in mapped}


class PairedLeafTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_paired_labels_and_missing_classes_are_accepted(self):
        ordinary,mapped=leaf_pair()
        original,mapping=validate_paired_leaves(ordinary,mapped,4)
        self.assertEqual(set(original),set(mapping))
        self.assertTrue(all(torch.equal(original[k].labels,mapping[k].labels) for k in original))

    def test_anchor_or_variable_state_is_rejected(self):
        for field in ['anchor','variables','optimizer']:
            ordinary,mapped=leaf_pair();setattr(mapped['batch-0'],field,torch.ones(1))
            with self.assertRaisesRegex(ValueError,'ephemeral'):
                validate_paired_leaves(ordinary,mapped,4)

    def test_unpaired_seed_labels_or_rows_are_rejected(self):
        for field in ['compile_seed','rows_compiled','labels']:
            ordinary,mapped=leaf_pair()
            if field=='labels':mapped['batch-0'].labels[0]=1
            else:setattr(mapped['batch-0'],field,getattr(mapped['batch-0'],field)+1)
            with self.assertRaisesRegex(ValueError,'Paired'):
                validate_paired_leaves(ordinary,mapped,4)

    def test_duplicate_missing_nonfinite_or_attached_leaves_are_rejected(self):
        for defect in ['duplicate','missing','nonfinite','attached']:
            ordinary,mapped=leaf_pair()
            if defect=='duplicate':mapped['batch-0'].leaf_id=mapped['batch-1'].leaf_id
            elif defect=='missing':mapped.pop('batch-0')
            elif defect=='nonfinite':mapped['batch-0'].tokens[0,0]=float('nan')
            else:mapped['batch-0'].tokens.requires_grad_(True)
            with self.assertRaises(ValueError):validate_paired_leaves(ordinary,mapped,4)


# The end-to-end fixture contains synthetic provenance records, not fitted
# quality evidence. It exercises the same artifact and rejection paths on CPU.
import hashlib
import itertools
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory, MERGER_PRECISION
from learned_deployment_memory_revision import compiler_state_sha256
from test_learned_deployment_memory_revision import DummyCompiler,DummyEncoder,DummyRuntime,dummy_config
from verify_composition_variant_revision import (
    ROOT,DATASETS,STATES,ARMS,LEVELS,atomic_json,audit_inputs,condition_key,sha,
    verify_artifact,verification_protocol,write_completion,
)


def arr_sha(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def full_fixture(temporary):
    root=Path(temporary);output=root/'variant';original=root/'original';training=root/'training'
    for folder in ['conditions','sources','artifacts','probabilities']:(output/folder).mkdir(parents=True)
    (original/'conditions').mkdir(parents=True);training.mkdir()
    key=condition_key('APSFailure',41,'iid');names=sorted(DATASETS);runtime=DummyRuntime();compiler=DummyCompiler()
    ordinary,mapped=leaf_pair()
    for family in [ordinary,mapped]:
        for i,leaf in enumerate(family.values()):leaf.compile_seed=410000+i
    fingerprints={kind:{k:l.fingerprint() for k,l in family.items()} for kind,family in [('ordinary',ordinary),('mapped',mapped)]}
    checkpoint=training/'selected_merger.pt';torch.save({'config':dummy_config(),'state_dict':compiler.state_dict()},checkpoint)
    backbone=root/'tabdpt1_2.safetensors';backbone.write_bytes(b'CPU checkpoint identity')
    manifest=root/'manifest.json';atomic_json({'checkpoints':[{'workspace_path':str(backbone),'sha256':sha(backbone)}],'library_sources':{}},manifest)
    selection={'step':900,'beta':.25,'identity_selected':False,'checkpoint_sha256':sha(checkpoint),'protocol_id':'synthetic-fixture'}
    atomic_json(selection,training/'selection.json')
    atomic_json({'protocol_id':'synthetic-fixture','config':{'smoke':False},'source_sha256':{}},training/'training_protocol.json')
    atomic_json({'complete':True,'selected_checkpoint_sha256':sha(checkpoint)},training/'training_completion.json')
    atomic_json({'protocol_id':'source-fixture','datasets':names,'seeds':[41,42,43],'orders':['iid','classsorted'],'smoke':False},original/'protocol.json')
    atomic_json({'protocol_id':'source-fixture','protocol_complete':True,'fresh_process_verification_complete':True,'observed_conditions':48,'observed_rows':240},original/'summary.json')
    (original/'fresh_process_verification.jsonl').write_text(''.join(json.dumps({'condition_key':condition_key(d,s,o),'protocol_id':'source-fixture','passed':True})+'\n'
        for d,s,o in itertools.product(names,[41,42,43],['iid','classsorted'])))
    calibration='a'*64
    original_record={'condition_key':key,'protocol_id':'source-fixture','condition_complete':True,
        'rows':[{'calibration_sha256':calibration}],
        'leaves':[{'leaf_id':k,'n_rows':l.rows_compiled,'split_sha256':str(i+1)*64,
            'class_counts':{str(c):int(l.rows_compiled if c==i%3 else 0) for c in range(3)}} for i,(k,l) in enumerate(ordinary.items())]}
    atomic_json(original_record,original/'conditions'/f'{key}.json')
    document=root/'locked.md';document.write_text('CPU fixture of the predeclared diagnostic\n')
    source_files=['benchmark_composition_leaf_revision.py','compile_composition_leaf_revision.py',
        'learned_deployment_memory_bf16_revision.py','learned_deployment_memory_revision.py']
    protocol={'version':'paired_anchored_leaf_factorial_v1','smoke':True,'datasets':['APSFailure'],'seeds':[41],'orders':['iid'],
        'states':list(STATES),'arms':list(ARMS),'expected_conditions':1,'expected_rows':16,'expected_exports':2,'expected_source_leaves':8,
        'levels':list(LEVELS),'steps':100,'lr':.03,'kl_weight':1.,'calibration_rows':512,'calibration_seed':2027,'shards':4,'test_cap':2000,
        'beta':.25,'merger_precision':MERGER_PRECISION,'timing_repeats':3,'source_sha256':{n:sha(ROOT/n) for n in source_files},
        'locked_protocol_path':str(document),'locked_protocol_sha256':sha(document),'locked_protocol_text':document.read_text(),
        'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'selection':str(training/'selection.json'),
        'selection_sha256':sha(training/'selection.json'),'selection_record':selection,
        'training_protocol_sha256':sha(training/'training_protocol.json'),'training_completion_sha256':sha(training/'training_completion.json'),
        'checkpoint_manifest_path':str(manifest),'checkpoint_manifest_sha256':sha(manifest),'backbone_sha256':sha(backbone),
        'source_directory':str(original),'original_split_source_directory':str(original),
        'original_evidence_sha256':{n:sha(original/n) for n in ['protocol.json','summary.json','fresh_process_verification.jsonl']},
        'original_split_manifests':{key:sha(original/'conditions'/f'{key}.json')}}
    protocol['protocol_id']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16];pid=protocol['protocol_id']
    atomic_json(protocol,output/'protocol.json')
    atomic_json({'protocol_id':pid,'conditions':[key],'cells':[{'condition_key':key,'state':s,'arm':a} for s in STATES for a in ARMS]},output/'expected_grid.json')
    atomic_json({'protocol_id':pid,'protocol_sha256':sha(output/'protocol.json'),'expected_grid_sha256':sha(output/'expected_grid.json'),
        'checkpoint_sha256':sha(checkpoint),'source_sha256':protocol['source_sha256'],'expected_conditions':1,'expected_rows':16,'stage':'initial_seed41'},output/'run_manifest.json')
    atomic_json({'protocol_id':pid,'backbone_path':str(backbone),'backbone_sha256':sha(backbone),
        'model_state_sha256':compiler_state_sha256(runtime.model)},output/'runtime_manifest.json')
    encoder=DummyEncoder();source_path=output/'sources'/f'{key}.pkl'
    source={'format':'paired-ordinary-anchored-leaves-v1','condition_key':key,'protocol_id':pid,'encoder':encoder,
        'n_classes':3,'levels':LEVELS,'merge_seed':41,'ordinary_leaves':ordinary,'mapped_leaves':mapped,
        'leaf_fingerprints':fingerprints,'calibration_sha256':calibration,'compiler_checkpoint_sha256':sha(checkpoint),
        'backbone_sha256':sha(backbone),'beta':.25,'guarantee':'structural only','merger_precision':MERGER_PRECISION}
    source_path.write_bytes(pickle.dumps(source,protocol=5))
    fits=[]
    for i,(k,leaf) in enumerate(ordinary.items()):
        n=leaf.rows_compiled;seed=leaf.compile_seed
        halves=np.array_split(np.random.default_rng(seed+1234).permutation(n),2)
        gen=torch.Generator(device='cpu').manual_seed(seed);draws=hashlib.sha256()
        for _ in range(100):
            sample=torch.randint(n,(min(512,n),),generator=gen);prefix=LEVELS[int(torch.randint(3,(1,),generator=gen))]
            draws.update(sample.numpy().tobytes());draws.update(np.asarray([prefix],dtype=np.int64).tobytes())
        audit={'actual_local_inputs_match_plan':True,'initial_context_exact':True,'encoded_pool_sha256':'b'*64,
            'initial_tokens_sha256':'c'*64,'initial_labels_sha256':arr_sha(leaf.labels.numpy().astype(np.int64)),
            'teacher_fold_output_sha256':['d'*64,'e'*64],'first_context_sha256':'f'*64,'initial_indices_sha256':'a'*64,
            'oof_half_sha256':[arr_sha(v) for v in halves],'minibatch_prefix_sha256':draws.hexdigest(),
            'gradient_checks':{g:{'count':100,'all_finite':True,'nonzero_count':100,'norm_min':.1,'norm_max':1.} for g in ['context','variables']}}
        matched=[n for n in audit if n.endswith('sha256')]
        common={'encoding_seconds':.01,'teacher_seconds':.01,'optimize_seconds':.1,'compile_seconds':.12,'n_shard_rows':n,'unique_init_rows':min(512,n)}
        mapped_stats={**common,'composition_beta':.25,'initial_output_exact':True,'compiler_forward_calls':101,'shared_compiler_frozen':True,
            'anchor_stored':False,'stored_slot_values':leaf.tokens.numel(),'trainable_slot_values':leaf.tokens.numel()}
        fits.append({'leaf_id':k,'compile_seed':seed,'n_rows':n,'rows_compiled':n,'split_sha256':str(i+1)*64,
            'class_counts':original_record['leaves'][i]['class_counts'],'ordinary_fingerprint':leaf.fingerprint(),
            'mapped_fingerprint':mapped[k].fingerprint(),'same_fixed_labels':True,'ordinary_compile':common,'mapped_compile':mapped_stats,
            'paired_audit':{'all_paired_inputs_exact':True,'matched_fields':matched,'ordinary':copy.deepcopy(audit),'mapped':copy.deepcopy(audit)}})
    frame=pd.DataFrame(np.ones((32,3),dtype=np.float32));rows=[];checks=[];probabilities={'y_test':np.arange(32)%3}
    for state in STATES:
        ids=list(ordinary) if state=='fourth_arrival' else list(ordinary)[1:]
        memory=BF16LearnedDeploymentMemory(encoder,3,compiler,merge_seed=41,beta=.25,
            compiler_config=dummy_config(),checkpoint_path=checkpoint,backbone_identity=sha(backbone))
        memory.leaves={k:mapped[k] for k in ids};memory.rebuild()
        artifact=output/'artifacts'/f'{key}--{state}.pkl';memory.export(artifact)
        probe=artifact.with_suffix('.probe.pkl')
        values={k:memory.predict(frame,runtime,k).cpu().numpy() for k in LEVELS}
        probe.write_bytes(pickle.dumps({'raw_test_frame':frame,'expected_log_probs':values,'state':state,'expected_leaf_ids':ids,'condition_key':key},protocol=5))
        checks.append({'state':state,'artifact':str(artifact),'artifact_sha256':sha(artifact),'probe':str(probe),'probe_sha256':sha(probe),
            'expected_leaf_ids':ids,'leaf_fingerprints':{kind:{k:v[k] for k in ids} for kind,v in fingerprints.items()},
            'reload_errors':{str(k):0. for k in LEVELS},'fresh_survivor_reconstruction_exact':True,'prefix_slices_exact':True,'removed_leaf_absent_from_lineage':True})
        for arm in ARMS:
            rows.append({'dataset':'APSFailure','seed':41,'fold':0,'order':'iid','state':state,'arm':arm,'protocol_id':pid,
                'auc':.7,'accuracy':.5,'log_loss':1.,'batch1_seconds':.01,'batch1000_seconds':.02,
                'n_test':32,'n_classes':3,'n_leaves':len(ids),'k':512*len(ids) if arm.endswith('_union') else 512})
            probabilities[f'{state}__{arm}']=np.full((32,3),1/3,dtype=np.float32)
    probability_path=output/'probabilities'/f'{key}.npz';np.savez_compressed(probability_path,**probabilities)
    shared={'compiler':compiler_state_sha256(compiler),'backbone':compiler_state_sha256(runtime.model)}
    record={'condition_key':key,'dataset':'APSFailure','seed':41,'order':'iid','protocol_id':pid,'complete':True,'rows':rows,'checks':checks,
        'source_artifact':str(source_path),'source_sha256':sha(source_path),'probability_artifact':str(probability_path),'probability_sha256':sha(probability_path),
        'calibration_sha256':calibration,'fit_records':fits,'source_leaf_fingerprints_before':fingerprints,'source_leaf_fingerprints_after':fingerprints,
        'shared_state_before':shared,'shared_state_after':shared,'all_paired_inputs_exact':True,'shared_weights_unchanged':True,'source_leaves_unchanged':True}
    atomic_json(record,output/'conditions'/f'{key}.json');pd.DataFrame(rows).to_csv(output/'results.csv',index=False)
    completion={'status':'complete','complete':True,'protocol_id':pid,'conditions':1,'rows':16,'errors':0,'results_sha256':sha(output/'results.csv'),
        **{name+'_sha256':sha(output/(name+'.json')) for name in ['protocol','expected_grid','run_manifest','runtime_manifest']}}
    atomic_json(completion,output/'completion.json')
    return output,protocol,record


class CompositionVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_complete_cpu_artifact_verification_and_exact_completion_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            output,protocol,_=full_fixture(temp);audited=audit_inputs(output);condition=audited['conditions'][0]
            records=[verify_artifact(condition,c,protocol,DummyRuntime(),compiler_factory=DummyCompiler) for c in condition['checks']]
            self.assertTrue(all(r['passed'] and r['max_logprob_error']==0 for r in records))
            self.assertFalse(records[0]['deleted_batch0_absent']);self.assertTrue(records[1]['deleted_batch0_absent'])
            verification=verification_protocol(audited);atomic_json(verification,output/'fresh_process_protocol.json')
            completion=write_completion(output,records,verification)
            self.assertTrue(completion['all_passed']);self.assertEqual(completion['verified_artifacts'],2)
            failed=write_completion(output,[records[0],records[0]],verification)
            self.assertFalse(failed['all_passed']);self.assertFalse(failed['exact_condition_state_grid'])

    def test_missing_duplicate_and_nonfinite_score_rows_fail(self):
        for problem in ['missing','duplicate','nonfinite']:
            with tempfile.TemporaryDirectory() as temp:
                output,_,_=full_fixture(temp);frame=pd.read_csv(output/'results.csv')
                if problem=='missing':frame=frame.iloc[:-1]
                elif problem=='duplicate':frame=pd.concat([frame.iloc[:-1],frame.iloc[:1]])
                else:frame.loc[0,'auc']=float('nan')
                frame.to_csv(output/'results.csv',index=False)
                completion=json.loads((output/'completion.json').read_text());completion['results_sha256']=sha(output/'results.csv')
                atomic_json(completion,output/'completion.json')
                with self.assertRaises(ValueError):audit_inputs(output)

    def test_tampered_pair_teacher_hash_or_missing_gradient_audit_fails(self):
        for problem in ['teacher','gradient']:
            with tempfile.TemporaryDirectory() as temp:
                output,_,record=full_fixture(temp)
                fit=record['fit_records'][0]['paired_audit']['mapped']
                if problem=='teacher':fit['teacher_fold_output_sha256'][0]='9'*64
                else:fit['gradient_checks']['variables']['count']=99
                atomic_json(record,output/'conditions'/f"{record['condition_key']}.json")
                with self.assertRaises(ValueError):audit_inputs(output)

    def test_removed_leaf_reintroduced_or_probe_precision_corrupted_fails(self):
        for problem in ['removed','precision','probe','metadata','lineage','extra_state']:
            with tempfile.TemporaryDirectory() as temp:
                output,protocol,condition=full_fixture(temp);check=condition['checks'][1]
                path=Path(check['artifact']);payload=pickle.loads(path.read_bytes())
                if problem=='removed':
                    source=pickle.loads(Path(condition['source_artifact']).read_bytes());payload['leaves'].append(source['mapped_leaves']['batch-0'])
                elif problem=='precision':payload.pop('merger_precision')
                elif problem=='metadata':payload['leaves'][0].compile_seed+=1
                elif problem=='lineage':payload['root_lineage']=[('batch-0',0)]
                elif problem=='extra_state':payload['anchor']=torch.ones(512,3)
                else:
                    probe_path=Path(check['probe']);probe=pickle.loads(probe_path.read_bytes());probe['expected_log_probs'][128][0,0]=float('nan')
                    probe_path.write_bytes(pickle.dumps(probe,protocol=5));check['probe_sha256']=sha(probe_path)
                if problem!='probe':path.write_bytes(pickle.dumps(payload,protocol=5));check['artifact_sha256']=sha(path)
                with self.assertRaises(ValueError):verify_artifact(condition,check,protocol,DummyRuntime(),compiler_factory=DummyCompiler)

    def test_unexpected_source_file_and_stale_original_provenance_fail(self):
        for problem in ['extra','source']:
            with tempfile.TemporaryDirectory() as temp:
                output,protocol,_=full_fixture(temp)
                if problem=='extra':(output/'sources/extra.pkl').write_bytes(b'bad')
                else:(Path(protocol['source_directory'])/'summary.json').write_text('{}')
                with self.assertRaises(ValueError):audit_inputs(output)


class CompositionFreshProcessTests(unittest.TestCase):
    def test_new_process_reads_only_saved_cpu_artifacts(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as temporary:
            output,_,_=full_fixture(temporary)
            code="""import json,sys,torch
from verify_composition_variant_revision import audit_inputs,block_dataset_loaders,verify_artifact
from test_learned_deployment_memory_revision import DummyCompiler,DummyRuntime
torch.set_num_threads(1)
block_dataset_loaders()
audited=audit_inputs(sys.argv[1])
checks=[verify_artifact(c,k,audited['protocol'],DummyRuntime(),compiler_factory=DummyCompiler)
        for c in audited['conditions'] for k in c['checks']]
assert len(checks)==2 and all(c['passed'] and c['max_logprob_error']==0 for c in checks)
print(json.dumps({'artifacts':len(checks),'max_error':max(c['max_logprob_error'] for c in checks)}))
"""
            result=subprocess.run([sys.executable,'-c',code,str(output)],cwd=ROOT,
                                  check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(result.stdout),{'artifacts':2,'max_error':0.})


class ClassCountRepresentationTests(unittest.TestCase):
    def test_missing_known_classes_and_explicit_zeros_are_equivalent(self):
        from verify_composition_variant_revision import canonical_class_counts
        self.assertEqual(canonical_class_counts({'0':20},n_classes=3,n_rows=20),
                         canonical_class_counts({'0':20,'1':0,'2':0},n_classes=3,n_rows=20))
        self.assertEqual(canonical_class_counts({'2':20},n_classes=3,n_rows=20),(0,0,20))

    def test_unknown_negative_malformed_and_wrong_total_counts_fail(self):
        from verify_composition_variant_revision import canonical_class_counts
        malformed=[{'0':20,'3':0},{'0':20,'-1':0},{'00':20},{0:20},
                   {'0':20.,'1':0},{'0':True,'1':19},{'0':21,'1':-1},
                   {'0':19},{'0':21},{'0':'20'},[],{}]
        for counts in malformed:
            with self.subTest(counts=counts),self.assertRaises(ValueError):
                canonical_class_counts(counts,n_classes=3,n_rows=20)

    def test_paired_fit_accepts_only_representation_change(self):
        from verify_composition_variant_revision import _audit_fit_records
        with tempfile.TemporaryDirectory() as temporary:
            output,protocol,record=full_fixture(temporary)
            source=pickle.loads(Path(record['source_artifact']).read_bytes())
            original_path=Path(protocol['source_directory'])/'conditions'/f"{record['condition_key']}.json"
            original=json.loads(original_path.read_text())
            for leaf in original['leaves']:
                leaf['class_counts']={key:value for key,value in leaf['class_counts'].items() if value}
            _audit_fit_records(record,source['ordinary_leaves'],source['mapped_leaves'],original,protocol,3)
            changed=copy.deepcopy(record)
            changed['fit_records'][0]['class_counts']={'0':19,'1':1,'2':0}
            with self.assertRaisesRegex(ValueError,'original shard'):
                _audit_fit_records(changed,source['ordinary_leaves'],source['mapped_leaves'],original,protocol,3)
            original['leaves'][0]['class_counts']['3']=0
            with self.assertRaisesRegex(ValueError,'unknown'):
                _audit_fit_records(record,source['ordinary_leaves'],source['mapped_leaves'],original,protocol,3)


if __name__=='__main__':unittest.main()
