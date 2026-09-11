#!/usr/bin/env python3
"""Independent CPU audit of fixed-arm support expansion; no model or CUDA calls.

Reuse the independently implemented confirmation auditor's rank/metric/fit checks,
not the training runner's metrics. Historical original-eight and prospective-six
results are read immutably; all new outputs live under the expansion directory.
"""
from __future__ import annotations
import argparse
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HELPER = ROOT / 'experiments/revision_mechanism_2026_09_09/audit_confirmation.py'
spec = importlib.util.spec_from_file_location('independent_confirmation_audit', HELPER)
ind = importlib.util.module_from_spec(spec); spec.loader.exec_module(ind)
require, sha, read, arrays, equal, write = ind.require, ind.sha, ind.read, ind.arrays, ind.equal, ind.write
ARMS = ['original', 'enrich01_sameinit', 'enrich05_sameinit', 'enrich05_newinit']
OLD = ROOT / 'results/review_revision/failure_mechanism/coverage_intervention'
PROSPECTIVE = ROOT / 'results/review_revision/mechanism_confirmation/primary'
METRICS = ['margin_auc', 'auc', 'nll_lp', 'class0_nll_lp', 'class1_nll_lp', 'confidence', 'positive_probability']

class Checks:
    def __init__(self): self.hashes = 0; self.array_checks = 0
    def hash(self, path, digest):
        require(sha(path) == digest, 'Hash mismatch: ' + str(path)); self.hashes += 1
    def array(self, a, b, label):
        equal(a,b,label); self.array_checks += 1


def raw_sources_and_compatibility(base,c):
    """Rebuild official splits, calibration and shard features without prep helpers."""
    import csv
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from sklearn.model_selection import train_test_split
    from deployment_memory_revision import CalibrationEncoder
    ns={'o':'http://openml.org/openml'}
    manifest=read(base/'eligibility_manifest.json');complete=read(base/'prepared/completion.json')
    c.hash(base/'eligibility_manifest.json',complete['eligibility_manifest_sha256'])
    c.hash(ROOT/manifest['main_35_protocol'],manifest['main_35_protocol_sha256'])
    c.hash(ROOT/manifest['old_8_protocol'],manifest['old_8_protocol_sha256'])
    main=read(ROOT/manifest['main_35_protocol']);original=read(ROOT/manifest['old_8_protocol'])
    old_names={r['dataset'] for r in original['conditions'] if r['cohort']=='original'}
    require(set(r['dataset'] for r in manifest['records'])==set(main['datasets']) and len(manifest['records'])==35,'Canonical 35-task universe')
    eligible_names=[];added_names=[];old_count=0;raw_checks=0
    compat=read(base/'old_eight_compatibility.json');c.hash(base/'old_eight_compatibility.json',complete['old_eight_compatibility_sha256'])
    require(compat['passed'] and compat['conditions']==24,'Old-eight compatibility record')
    old_records={r['condition_key']:r for r in compat['records']}
    for r in manifest['records']:
        name=r['dataset'];require(r['previous_eight']==(name in old_names),'Original-eight membership')
        for label,path in r['source_paths'].items():c.hash(ROOT/path,r['source_sha256'][label])
        task=ET.parse(ROOT/r['source_paths']['task']).getroot();description=ET.parse(ROOT/r['source_paths']['description']).getroot()
        require(int(task.find('.//o:data_set_id',ns).text)==r['dataset_id'] and task.find('.//o:target_feature',ns).text==r['target'],'Official task identity')
        require(description.find('o:name',ns).text[:40].replace('/','_')==name,'Official dataset identity')
        target=r['target'];table=pd.read_parquet(ROOT/r['source_paths']['parquet'],columns=None if r['eligible'] else [target])
        nonmissing=np.flatnonzero(table[target].notna().to_numpy());labels,vocabulary=pd.factorize(table.iloc[nonmissing][target]);labels=labels.astype(np.int64)
        remap=np.full(len(table),-1,np.int64);remap[nonmissing]=np.arange(len(nonmissing));official={'TRAIN':[],'TEST':[]}
        with (ROOT/r['source_paths']['splits']).open() as stream:
            for line in stream:
                if line.strip().lower()=='@data':break
            for fields in csv.reader(stream):
                if len(fields)!=4:continue
                role,row,repeat,fold=fields
                if int(repeat)==0 and int(fold)==0:official[role].append(int(row))
        train0=np.asarray(official['TRAIN'],np.int64);test0=np.asarray(official['TEST'],np.int64)
        train=remap[train0];train=train[train>=0];test=remap[test0];test=test[test>=0]
        cap=np.arange(len(train))
        if len(train)>16000:cap,_=train_test_split(cap,train_size=16000,stratify=labels[train],random_state=2027)
        train=train[cap];y=labels[train];ty=labels[test];train_global=nonmissing[train];test_global=nonmissing[test]
        require(not np.intersect1d(train_global,test_global).size,'Raw train/test overlap')
        cal,pool=train_test_split(np.arange(len(train)),train_size=512,stratify=y,random_state=2027);cal=np.sort(cal)
        test_idx=np.arange(len(test))
        if len(test)>2000:test_idx,_=train_test_split(test_idx,train_size=2000,stratify=ty,random_state=4040);test_idx=np.sort(test_idx)
        require(len(y)==r['n_train'] and len(ty)==r['n_test'] and len(test_idx)==r['n_evaluated_test'] and len(vocabulary)==r['n_classes'],'Raw dataset counts')
        require([str(x) for x in vocabulary]==r['label_vocabulary'],'Original factorized labels')
        require(ind.array_sha(train_global)==r['train_global_positions_sha256'] and ind.array_sha(test_idx)==r['test_selected_positions_sha256'] and ind.array_sha(cal)==r['calibration_positions_sha256'],'Split fingerprints')
        parts_by_seed={};is_eligible=len(vocabulary)==2
        for seed in [41,42,43]:
            ordered=pool[np.argsort(y[pool]+np.random.default_rng(seed).uniform(0,.5,len(pool)))]
            parts=np.array_split(ordered,4);parts_by_seed[seed]=parts;n=len(parts[0]);pure=bool(np.all(y[parts[0]]==0));donors=int(np.sum(y[np.concatenate(parts[1:])]==1));outgoing=max(n-512,0) if pure else 0
            wanted=[max(1,int(round(f*n))) for f in [.01,.05]]
            is_eligible=is_eligible and min(map(len,parts))>=512 and pure and min(outgoing,donors)>=max(wanted)
            row=next(x for x in r['conditions'] if x['seed']==seed)
            require(row['shard_sizes']==list(map(len,parts)) and row['shard_class_counts']==[np.bincount(y[p],minlength=len(vocabulary)).tolist() for p in parts],'Structural counts')
        require(bool(is_eligible)==r['eligible'],'Outcome-blind eligibility rule '+name)
        if not is_eligible:continue
        eligible_names.append(name)
        feature_tree=ET.parse(ROOT/r['source_paths']['features']).getroot();ignored=[]
        for node in feature_tree.findall('o:feature',ns):
            flags=[node.find('o:'+flag,ns) for flag in ['is_ignore','is_row_identifier']]
            if any(flag is not None and flag.text=='true' for flag in flags):ignored.append(node.find('o:name',ns).text)
        feature_frame=table.drop(columns=[target,*ignored]).iloc[nonmissing].reset_index(drop=True)
        train_frame=feature_frame.iloc[train].reset_index(drop=True);test_frame=feature_frame.iloc[test].reset_index(drop=True)
        encoder=CalibrationEncoder.fit(train_frame.iloc[cal],SimpleNamespace(max_features=128,model=SimpleNamespace(clip_sigma=8.)))
        norm_test=encoder.normalized(test_frame.iloc[test_idx]);norm_cal=encoder.normalized(train_frame.iloc[cal])
        if not r['previous_eight']:
            added_names.append(name);split=arrays(base/'splits'/(name+'.npz'));side=read(base/'splits'/(name+'.json'))
            require(side['feature_names']==list(feature_frame.columns) and side['ignored_features']==ignored,'Feature roles')
            expected_split={'train_global_positions':train_global,'test_global_positions':test_global,'train_cap_indices':cap,'train_official_global_positions':train0,'test_official_global_positions':test0,'train_labels':y,'test_labels':ty,'selected_test':test_idx,'calibration':cal,'pool':pool}
            for label,value in expected_split.items():c.array(split[label],value,'Raw split '+name+label)
            saved_state=arrays(base/'calibration_state'/(name+'.npz'));state=read(base/'calibration_state'/(name+'.json'))
            for label in ['scaler_mean','scaler_scale','first_lower','first_upper','norm_mean','norm_scale','last_lower','last_upper']:c.array(saved_state[label],getattr(encoder,label),'Calibration state '+name+label)
            transform=encoder.frame_transformer;fs=state['frame']
            require(fs['columns']==list(transform.columns_) and fs['medians']==transform.medians_ and fs['has_pca']==(transform.pca_ is not None),'Calibration fitted feature state')
            maps={str(k):[[v.item() if isinstance(v,np.generic) else v,int(n)] for v,n in values.items()] for k,values in transform.category_maps_.items()}
            require(fs['category_maps']==maps,'Calibration category vocabulary')
            if transform.pca_ is not None:
                for label in ['components','mean','explained_variance','explained_variance_ratio','singular_values']:c.array(saved_state['pca_'+label],getattr(transform.pca_,label+'_'),'Calibration PCA state')
        for seed,parts in parts_by_seed.items():
            key=f'{name}--s{seed}--classsorted';expected={'normalized_test_features':norm_test,'test_labels':ty[test_idx],'test_positions':test_idx,'calibration_positions':cal}
            extras={'calibration_labels':y[cal],'normalized_calibration_features':norm_cal,'calibration_global_positions':train_global[cal],'test_global_positions':test_global[test_idx],'train_global_positions':train_global,'train_cap_indices':cap}
            for i,part in enumerate(parts):
                expected.update({f'shard_{i}_features':encoder.normalized(train_frame.iloc[part]),f'shard_{i}_labels':y[part],f'shard_{i}_positions':part,f'initial_{i}_indices':ind.independent_order(y[part],512,seed*10000+i)})
                extras[f'shard_{i}_global_positions']=train_global[part]
            if r['previous_eight']:
                rec=old_records[key];f=arrays(ROOT/rec['old_fixture']);c.hash(ROOT/rec['old_fixture'],rec['old_fixture_sha256']);old_count+=1
                require(set(rec['exact_fields'])==set(expected),'Old-eight compatible-field grid')
            else:
                f=arrays(base/'prepared'/key/'source.npz');expected.update(extras)
            for label,value in expected.items():c.array(f[label],value,'Raw reconstruction '+key+label);raw_checks+=1
        print('RAW SOURCE AUDITED '+name,flush=True)
    require(len(eligible_names)==20 and len(added_names)==12 and old_count==24,'Eligible/additional/original cohort counts')
    require(sorted(added_names)==sorted(manifest['additional_datasets'])==sorted({r['dataset'] for r in complete['records']}),'Prepared added cohort')
    return {'eligible_datasets':sorted(eligible_names),'added_datasets':sorted(added_names),'original_compatible_conditions':old_count,'raw_array_comparisons':raw_checks,'eligibility_manifest_sha256':sha(base/'eligibility_manifest.json'),'old_eight_compatibility_sha256':sha(base/'old_eight_compatibility.json')}


def preparation(base):
    """Audit hashed source and deterministic record swaps; raw reconstruction below."""
    c = Checks(); prep = base/'prepared'; done = read(prep/'completion.json')
    require(done['complete'], 'Preparation incomplete')
    records = done['records']; names = sorted({r['dataset'] for r in records})
    require(len(records) == 3*len(names) and len({r['condition_key'] for r in records}) == len(records), 'Preparation grid')
    require(set(done['fixtures']) == {r['condition_key'] for r in records}, 'Fixture key grid')
    for name in names: require(sorted(r['seed'] for r in records if r['dataset']==name)==[41,42,43], 'Seed grid '+name)
    pp = base/'preparation_protocol.json'
    if pp.exists():
        protocol = read(pp)
        if 'preparation_protocol_sha256' in done: c.hash(pp, done['preparation_protocol_sha256'])
        for path, digest in protocol.get('source_sha256',{}).items(): c.hash(ROOT/path,digest)
    raw_audit = raw_sources_and_compatibility(base,c)
    result_rows = []
    for record in records:
        key = record['condition_key']; d = prep/key; bind = done['fixtures'][key]
        c.hash(d/'source.npz',bind['source_npz_sha256']); c.hash(d/'preparation.json',bind['preparation_json_sha256'])
        f = arrays(d/'source.npz'); meta = read(d/'preparation.json'); n = len(f['shard_0_labels']); seed = int(record['seed'])*10000
        require(n>512 and np.all(f['shard_0_labels']==0), 'First-leaf support eligibility '+key)
        for i in range(4):
            require(len(f[f'shard_{i}_labels'])>=512,'Undersized shard')
            c.array(f[f'initial_{i}_indices'],ind.independent_order(f[f'shard_{i}_labels'],512,seed+i),'Independent initializer '+key)
            require(f[f'shard_{i}_features'].shape[0]==len(f[f'shard_{i}_positions'])==len(f[f'shard_{i}_labels']), 'Source shape')
        positions = np.concatenate([f[f'shard_{i}_positions'] for i in range(4)])
        require(len(np.unique(positions))==len(positions) and not np.intersect1d(positions,f['calibration_positions']).size,'Training/calibration role overlap')
        require(len(f['calibration_positions'])==512 and len(f['test_labels'])<=2000 and set(np.unique(f['test_labels']))=={0,1},'Evaluation/calibration shape')
        # Test positions index a separate official table; do not compare their integers with training indices.
        idx = f['initial_0_indices']; rng = np.random.default_rng(seed+23001)
        candidates = rng.permutation(np.setdiff1d(np.arange(n),idx))
        donors = np.asarray([(i,int(j)) for i in range(1,4) for j in np.flatnonzero(f[f'shard_{i}_labels']==1)],dtype=np.int64)
        donors = donors[rng.permutation(len(donors))]
        amounts = {x:min(max(1,int(round(n*x))),len(candidates),len(donors)) for x in [.01,.05]}
        require(0<amounts[.01]<amounts[.05], 'Non-nested eligible swap counts')
        current = {}
        for tag in ARMS:
            p=d/(tag+'.npz'); c.hash(p,bind['arms'][tag]); a=arrays(p); current[tag]=a
            fraction = 0 if tag=='original' else .01 if tag=='enrich01_sameinit' else .05
            q=0 if fraction==0 else amounts[fraction]; replacements=candidates[:q]; source=donors[:q]
            c.array(a['replaced_first_positions'],replacements,'Swap destinations')
            c.array(a['donor_shard_and_local_positions'],source.reshape(-1,2),'Swap donors')
            changed={field:[f[f'shard_{i}_{field}'].copy() for i in range(4)] for field in ['features','labels','positions']}
            for dest,(i,j) in zip(replacements,source):
                for values in changed.values(): values[0][dest],values[i][j]=values[i][j].copy(),values[0][dest].copy()
            for field,values in changed.items():
                c.array(a[field],values[0],'Whole-record swap '+field)
                c.array(values[0][idx],f['shard_0_'+field][idx],'Protected initializer '+field)
            for i in range(1,4): c.array(a[f'counterfactual_shard_{i}_positions'],changed['positions'][i],'Counterfactual positions')
            c.array(np.sort(np.concatenate(changed['positions'].copy())),np.sort(positions),'Full training record multiset')
            c.array(a['outgoing_global_positions'],f['shard_0_positions'][replacements],'Outgoing identities')
            c.array(a['incoming_global_positions'],changed['positions'][0][replacements],'Incoming identities')
            expect_idx=ind.independent_order(a['labels'],512,seed) if tag=='enrich05_newinit' else idx
            c.array(a['initial_indices'],expect_idx,'Initializer policy')
            c.array(a['initial_labels'],a['labels'][expect_idx].astype(np.float32),'Initializer labels')
            c.array(a['original_initial_indices'],idx,'Original initializer indices')
            c.array(a['original_initial_labels'],f['shard_0_labels'][idx].astype(np.float32),'Original initializer labels')
        for field in ['features','labels','positions','replaced_first_positions','donor_shard_and_local_positions']:
            c.array(current['enrich05_sameinit'][field],current['enrich05_newinit'][field],'Same enriched pool '+field)
        result_rows.append({'condition_key':key,'dataset':record['dataset'],'seed':record['seed'],'first_shard_size':n,'swap01':amounts[.01],'swap05':amounts[.05],'fraction01':amounts[.01]/n,'fraction05':amounts[.05]/n})
        print('AUDITED PREPARATION '+key,flush=True)
    result={'passed':True,'conditions':len(records),'datasets':names,'hash_checks':c.hashes,'independent_array_checks':c.array_checks,'preparation_completion_sha256':sha(prep/'completion.json'),'auditor_sha256':sha(__file__),'independent_helper_sha256':sha(HELPER),'raw_source_audit':raw_audit,'conditions_checked':result_rows,'scope':'CPU reconstruction of pinned official raw splits, outcome-blind structural eligibility, calibration-only preprocessing, old8 fixture compatibility, independent selectors and full-record swaps. No GPU inference or optimization.'}
    write(base/'independent_preparation_audit.json',result)
    return result


def archive_rows(base, prospective=False):
    """Read immutable archives, re-score every global checkpoint and bind all files."""
    run=base if prospective else base/'primary'; p=read(run/'protocol.json' if prospective else base/'protocol.json'); done=read(run/'completion.json')
    require(done.get('complete',done.get('passed',False)),'Historical completion')
    require(done['protocol_sha256']==sha(run/'protocol.json' if prospective else base/'protocol.json'),'Historical protocol binding')
    records=p['records'] if prospective else p['conditions']; rows=[]; refs={}
    for r in records:
        d=run/('conditions' if prospective else 'fits')/r['condition_key']; c=read(d/'completion.json')
        require(sha(d/'completion.json')==done['condition_completion_sha256'][r['condition_key']],'Historical condition digest')
        for name,digest in c['files'].items(): require(sha(d/name)==digest,'Historical array identity')
        mapping={'original':'original_0','enrich05_sameinit':'enrich05_sameinit','enrich05_newinit':'enrich05_newinit'} if prospective else {tag:tag for tag in ARMS}
        for tag,saved_tag in mapping.items():
            z=arrays(d/(saved_tag+'.npz')); meta=read(d/(saved_tag+'.json')); require(sha(d/(saved_tag+'.npz'))==meta['array_sha256'],'Historical fit array hash')
            for i,step in enumerate(z['checkpoints']):
                values=ind.metrics(z['test_lp'][i],z['test_y']); reported=meta['history'][i]['test']
                for metric,v in values.items():
                    if v is None:require(reported[metric] is None,'Historical undefined metric')
                    else:require(abs(v-reported[metric])<1e-9,'Historical metric '+metric)
                rows.append({'dataset':r['dataset'],'seed':r['seed'],'tag':tag,'step':int(step),'panel':'test','origin':'prospective6' if prospective else 'old8',**values})
        refs[r['condition_key']]=sha(d/'completion.json')
    require(len({r['dataset'] for r in rows})==(6 if prospective else 8),'Historical cohort size')
    return rows,{'protocol_sha256':done['protocol_sha256'],'completion_sha256':sha(run/'completion.json'),'condition_completion_sha256':refs}


def summarize(frame, out):
    out.mkdir(parents=True,exist_ok=True);frame.rename(columns={'tag':'arm'}).to_csv(out/'all_cohort_metrics.csv',index=False)
    test=frame[frame.panel=='test']; effects=[]; summaries=[]
    groups={'original8':test[test.origin=='old8'],'added12':test[test.origin=='added'],'combined20':test[test.origin.isin(['old8','added'])],'sensitivity18':test[test.origin.isin(['old8','added']) & ~test.dataset.isin(['churn','polish_companies_bankruptcy'])],'prospective6':test[test.origin=='prospective6']}
    for cohort,part in groups.items():
        if part.empty:continue
        names=sorted(part.dataset.unique())
        for name in names:require(sorted(part[part.dataset==name].seed.unique())==[41,42,43],'Analysis seed grid')
        for metric in METRICS:
            wide=part.pivot(index=['dataset','seed'],columns=['tag','step'],values=metric).sort_index()
            if wide.isna().any().any():raise AssertionError('Missing analysis metric '+cohort+metric)
            contrasts={}; steps=[s for s in [25,100] if all((a,s) in wide for a in ['original','enrich05_sameinit','enrich05_newinit'])]
            for step in steps:
                for tag in ARMS:
                    if (tag,step) not in wide:continue
                    contrasts[tag+'_optimization_gain',step]=wide[tag,step]-wide[tag,0]
                    if tag!='original':contrasts[tag+'_vs_original',step]=wide[tag,step]-wide['original',step]
                contrasts['enrich05_newinit_vs_enrich05_sameinit_final',step]=wide['enrich05_newinit',step]-wide['enrich05_sameinit',step]
                contrasts['enrich05_newinit_vs_enrich05_sameinit_optimization',step]=(wide['enrich05_newinit',step]-wide['enrich05_newinit',0])-(wide['enrich05_sameinit',step]-wide['enrich05_sameinit',0])
                if ('enrich01_sameinit',step) in wide:contrasts['dose05_minus_dose01_final',step]=wide['enrich05_sameinit',step]-wide['enrich01_sameinit',step]
            contrasts['enrich05_newinit_vs_enrich05_sameinit_initial',0]=wide['enrich05_newinit',0]-wide['original',0]
            scale=100 if metric in ['auc','margin_auc'] else 1
            for (contrast,step),condition in contrasts.items():
                task=condition.groupby(level='dataset').mean()*scale;x=task.to_numpy();n=len(x)
                if cohort=='prospective6':draws=np.asarray(list(itertools.product(range(n),repeat=n)))
                else:draws=np.random.default_rng(2027).integers(n,size=(10000,n))
                boots=x[draws].mean(1);lo,hi=np.percentile(boots,[2.5,97.5]);loo=(x.sum()-x)/(n-1) if n>1 else x
                row={'cohort':cohort,'metric':metric,'comparison':contrast,'panel':'test','contrast':contrast,'step':step,'unit':'AUC points' if scale==100 else 'native','n_datasets':n,'mean':float(x.mean()),'ci_low':float(lo),'ci_high':float(hi),'positive_tasks':int((x>0).sum()),'negative_tasks':int((x<0).sum()),'tied_tasks':int((x==0).sum()),'positive_conditions':int((condition>0).sum()),'negative_conditions':int((condition<0).sum()),'leave_one_task_out_mean_min':float(loo.min()),'leave_one_task_out_mean_max':float(loo.max()),'bootstrap_resamples':len(draws),'dataset_differences':task.to_dict(),'task_effects':task.to_dict()};summaries.append(row)
                for (dataset,seed),value in condition.items():effects.append({'cohort':cohort,'dataset':dataset,'seed':seed,'metric':metric,'contrast':contrast,'step':step,'value':float(value*scale)})
    pd.DataFrame(effects).to_csv(out/'condition_effects.csv',index=False)
    dataset=pd.DataFrame(effects).groupby(['cohort','dataset','metric','contrast','step'],as_index=False).value.mean();dataset.to_csv(out/'dataset_effects.csv',index=False)
    test.groupby(['origin','dataset','tag','step'],as_index=False)[METRICS].mean().to_csv(out/'dataset_arm_metrics.csv',index=False)
    result={'scope':'Descriptive unadjusted paired dataset bootstrap after averaging three seeds. Old8 and added benchmark-seen tasks shown separately and as a compatible global-test aggregate. Prospective6 remains separate; no new sign-test decision and no change to its prespecified results. Local512 and historical full-local diagnostics are not pooled.','contrasts':summaries}
    write(out/'summary.json',result);return result


def fit_audit(base,smoke):
    run=base/('smoke' if smoke else 'primary');p=read(run/'protocol.json');done=read(run/'completion.json');prep=read(base/'prepared/completion.json')
    require(done.get('complete',done.get('passed',False)),'Run incomplete')
    require(p['steps']==(3 if smoke else 100) and p['checkpoints']==([0,1,3] if smoke else [0,25,100]),'Locked schedule')
    require(list(p.get('arms',p.get('fit_tags',[])))==ARMS,'Four arm grid')
    require(done['protocol_sha256']==sha(run/'protocol.json'),'Completion protocol hash')
    require(p['preparation_completion_sha256']==sha(base/'prepared/completion.json'),'Preparation changed')
    certificate=read(base/'independent_preparation_audit.json');require(certificate['passed'] and certificate['preparation_completion_sha256']==sha(base/'prepared/completion.json'),'Preparation audit stale')
    audit=ind.RunAudit(run)
    for path,digest in p['source_sha256'].items():
        audit.check_hash(ROOT/path,digest)
        snapshot=run/'source_snapshot'/path
        if snapshot.exists():audit.check_hash(snapshot,digest)
    audit.check_hash(ROOT/p['checkpoint']['path'],p['checkpoint']['sha256'])
    records=p['records'];require(done['conditions']==len(records) and done['fits']==4*len(records),'Completed fit grid')
    require(len(records)==1 if smoke else len(records)==len(prep['records']),'Condition grid')
    for r in records:
        key=r['condition_key'];d=run/'conditions'/key;src=base/'prepared'/key
        audit.check_hash(d/'completion.json',done['condition_completion_sha256'][key]);cd=read(d/'completion.json')
        require(cd['protocol_sha256']==sha(run/'protocol.json') and cd['fits']==4,'Condition completion')
        require(set(cd['files'])=={tag+ext for tag in ARMS for ext in ['.npz','.json']},'Condition output grid')
        for name,digest in cd['files'].items():audit.check_hash(d/name,digest)
        binding=prep['fixtures'][key];audit.check_hash(src/'source.npz',binding['source_npz_sha256']);audit.check_hash(src/'preparation.json',binding['preparation_json_sha256'])
        f=arrays(src/'source.npz');fits={}
        for tag in ARMS:
            audit.check_hash(src/(tag+'.npz'),binding['arms'][tag]);a=arrays(src/(tag+'.npz'))
            fixture={**f,'enriched_labels':a['labels'],'enriched_positions':a['positions'],'enriched_initial_indices':a['initial_indices']}
            fits[tag]=audit.audit_fit(r,fixture,d,tag)
            require(fits[tag]['initial_tokens'].shape==(512,512),'TabDPT slot width')
        for tag in ARMS[1:]:
            for field in ['test_y','sample_indices','sampled_prefix']:equal(fits[tag][field],fits['original'][field],'Matched original schedule '+field)
        for tag in ARMS[1:3]:
            for field in ['initial_tokens','initial_labels','initial_indices']:equal(fits[tag][field],fits['original'][field],'Shared initializer '+field)
            equal(fits[tag]['test_lp'][0],fits['original']['test_lp'][0],'Shared baseline predictions')
        for field in ['teacher_lp','teacher_half0','teacher_half1','sample_indices','sampled_prefix','pool_labels','pool_positions']:
            equal(fits['enrich05_sameinit'][field],fits['enrich05_newinit'][field],'Shared 5pct teacher/pool '+field)
        print('AUDITED FITS '+key,flush=True)
    rows=[{**r,'origin':'added'} for r in audit.fit_rows];out=run/'independent_analysis';out.mkdir(exist_ok=True);historical={}
    pd.DataFrame(rows).rename(columns={'tag':'arm'}).to_csv(out/'metrics.csv',index=False)
    if not smoke:
        oldrows,historical['old8']=archive_rows(OLD);prows,historical['prospective6']=archive_rows(PROSPECTIVE,True)
        require(not ({r['dataset'] for r in oldrows}&{r['dataset'] for r in rows}),'Duplicate task in old8/added aggregate')
        rows+=oldrows+prows;summarize(pd.DataFrame(rows),out)
    else:pass
    pd.DataFrame(audit.teacher_rows).to_csv(out/'teacher_metrics.csv',index=False)
    cert={'passed':True,'smoke':smoke,'conditions':len(records),'fits':4*len(records),'prediction_panels':len(audit.fit_rows),'numeric_fields':audit.numeric_checks,'undefined_fields':audit.undefined_checks,'max_metric_error':audit.max_error,'max_teacher_error':audit.teacher_max_error,'hash_checks':audit.hash_checks,'protocol_sha256':sha(run/'protocol.json'),'completion_sha256':sha(run/'completion.json'),'auditor_sha256':sha(__file__),'independent_helper_sha256':sha(HELPER),'historical_archive_bindings':historical,'analysis_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'scope':'Independent CPU recomputation of saved metrics and paired effects, selector/schedule/teacher/label identities. Stored zero round-trip/frozen flags checked, not independently rerun on GPU.'}
    write(run/'independent_cpu_audit.json',cert);return cert


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','fit']);parser.add_argument('--smoke',action='store_true');parser.add_argument('--base',type=Path,default=ROOT/'results/review_revision/support_expansion');args=parser.parse_args()
    require(not args.smoke or args.mode=='fit','Smoke applies only to fits')
    result=preparation(args.base) if args.mode=='prepare' else fit_audit(args.base,args.smoke)
    print(json.dumps({k:v for k,v in result.items() if k not in ['conditions_checked','historical_archive_bindings','analysis_sha256']},indent=2),flush=True)

if __name__=='__main__':main()
