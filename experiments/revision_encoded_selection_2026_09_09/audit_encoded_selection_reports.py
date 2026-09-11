#!/usr/bin/env python3
"""Independent effect/interval and fresh-process cost-ledger audit.

Reads completed ledgers; never imports the experiment runner or its analyzer.
The saved-artifact CPU audit is required for production scientific results.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_encoded_selection import ROOT, ORIGINAL, NATURAL, OBJECTIVES, sha, checked, require

MODES=('root128','root256','root512','full_union')
STATES=('arrival_0','arrival_1','arrival_2','arrival_3','delete_batch0')
ENDPOINTS=('arrival_3','delete_batch0')


def ci(values):
    values=np.asarray(values,dtype=np.float64);n=len(values)
    require(n in (4,8) and np.isfinite(values).all(),'Expected four/eight finite dataset differences')
    if n==4:
        # Independently enumerate every ordered bootstrap sample by base-4 digits.
        draws=np.column_stack([(np.arange(256)//(4**power))%4 for power in range(4)])
    else: draws=np.random.default_rng(2027).integers(n,size=(10000,n))
    means=np.take(values,draws).sum(axis=1)/n
    bounds=np.percentile(means,[2.5,97.5],method='linear')
    return {'mean_pp':float(np.sum(values)/n),'ci_low_pp':float(bounds[0]),'ci_high_pp':float(bounds[1]),
            'n_datasets':n,'wins':int(np.count_nonzero(values>0)),'ties':int(np.count_nonzero(values==0)),
            'losses':int(np.count_nonzero(values<0))}


def quality_audit(run):
    protocol=json.loads((run/'protocol.json').read_text())
    require(protocol['smoke'] is False,'Smoke cannot supply scientific comparisons')
    cert=json.loads((run/'independent_cpu_audit.json').read_text())
    require(cert['passed'] is True and cert['protocol_id']==protocol['protocol_id'] and cert['quality_rows']==2880 and cert['results_sha256']==sha(run/'results.csv'),'Independent completed artifact/metric certificate missing or stale')
    summary=json.loads((run/'analysis/quality_summary.json').read_text())
    require(summary['protocol_id']==protocol['protocol_id'] and summary['source_results_sha256']==sha(run/'results.csv'),'Summary points to different experiment')
    frame=pd.read_csv(run/'results.csv',float_precision='round_trip')
    frame['mode']=[f'root{int(k)}' if rep=='root' else 'full_union' for rep,k in zip(frame.representation,frame.k)]
    keys=['cohort','order','state_key','objective','mode','dataset']
    groups={key:sub for key,sub in frame.groupby(keys,sort=True)};unit={}
    for key,group in groups.items():
        require(len(group)==3 and set(group.seed)=={41,42,43},'Within-dataset seed grid differs')
        unit[key]=np.asarray([group[x].to_numpy(dtype=np.float64).sum()/3 for x in ('auc','accuracy','log_loss')])
    means=[];effects=[]
    for cohort,orders,names in [('original',('iid','classsorted'),ORIGINAL),('natural',('grouped','groupediid'),NATURAL)]:
        names=sorted(names)
        for order,state in itertools.product(orders,STATES):
            for arm,mode in itertools.product(OBJECTIVES,MODES):
                values=np.stack([unit[(cohort,order,state,arm,mode,name)] for name in names])
                avg=values.sum(axis=0)/len(names)
                means.append(dict(cohort=cohort,order=order,state_key=state,objective=arm,mode=mode,
                                  auc=float(avg[0]),accuracy=float(avg[1]),log_loss=float(avg[2])))
            for mode in MODES:
                delta={name:float(100*(unit[(cohort,order,state,'compiled_kl',mode,name)][0]-unit[(cohort,order,state,'encoded_selected',mode,name)][0])) for name in names}
                effects.append(dict(cohort=cohort,order=order,state_key=state,comparison='compiled_minus_encoded',mode=mode,
                    primary=state in ENDPOINTS and mode in ('root512','full_union'),dataset_differences_pp=delta,**ci(list(delta.values()))))
            for arm in OBJECTIVES:
                delta={name:float(100*(unit[(cohort,order,state,arm,'full_union',name)][0]-unit[(cohort,order,state,arm,'root512',name)][0])) for name in names}
                effects.append(dict(cohort=cohort,order=order,state_key=state,comparison='union_minus_root',objective=arm,
                    primary=state in ENDPOINTS,dataset_differences_pp=delta,**ci(list(delta.values()))))
    def mean_key(r):return tuple(r[k] for k in ('cohort','order','state_key','objective','mode'))
    def effect_key(r):return tuple(r[k] for k in ('cohort','order','state_key','comparison'))+(r.get('objective'),r.get('mode'))
    published_means={mean_key(r):r for r in summary['means']};published_effects={effect_key(r):r for r in summary['contrasts']}
    require(len(published_means)==len(means)==160 and len(published_effects)==len(effects)==120,'Summary mean/contrast count differs')
    max_error=0.
    for row in means:
        pub=published_means[mean_key(row)]
        for field in ('auc','accuracy','log_loss'):
            error=abs(row[field]-pub[field]);require(error<1e-10,'Aggregate mean mismatch');max_error=max(max_error,error)
    for row in effects:
        pub=published_effects[effect_key(row)]
        require(pub['primary']==row['primary'],'Primary comparison classification differs')
        for field in ('mean_pp','ci_low_pp','ci_high_pp','n_datasets','wins','ties','losses'):
            error=abs(row[field]-pub[field]);require(error<1e-10,'Effect/interval mismatch: '+str(effect_key(row))+' '+field);max_error=max(max_error,error)
        require(set(pub['dataset_differences_pp'])==set(row['dataset_differences_pp']),'Effect dataset set differs')
        for name,value in row['dataset_differences_pp'].items():
            error=abs(value-pub['dataset_differences_pp'][name]);require(error<1e-10,'Dataset effect differs');max_error=max(max_error,error)
    primary=[e for e in effects if e['primary']];require(len(primary)==32,'Expected32primary contrasts')
    return {'passed':True,'quality_summary_sha256':sha(run/'analysis/quality_summary.json'),
        'results_sha256':sha(run/'results.csv'),'aggregate_mean_rows_checked':160,'all_contrasts_checked':120,
        'primary_contrasts_checked':32,'max_numeric_error':max_error,'primary_contrasts':primary,
        'independence':'CSV-only seed averaging, independent bootstrap enumeration/rng calculations; no shared analyzer/helper imports.'}


def frame_hash(frame):
    schema={'columns':[str(c) for c in frame.columns],'dtypes':[str(d) for d in frame.dtypes],
            'index_names':[str(n) for n in frame.index.names],'shape':list(frame.shape)}
    h=hashlib.sha256(json.dumps(schema,sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
    return h.hexdigest()


def cost_audit(run,compare_summary=True):
    import pickle
    experiment=json.loads((run/'protocol.json').read_text());directory=run/'serving'
    protocol=json.loads((directory/'protocol.json').read_text());completion=json.loads((directory/'completion.json').read_text())
    n=experiment['expected_conditions']
    require(completion['passed'] is True and completion['completed_conditions']==n,'Serving run incomplete')
    for field,count in [('probe_checks',40),('removal_probe_checks',8),('serving_calls',80),('removal_calls',20)]:
        require(completion[field]==n*count,'Serving count differs: '+field)
    require(completion['serving_protocol_sha256']==sha(directory/'protocol.json') and protocol['source_protocol_sha256']==sha(run/'protocol.json'),'Serving protocol binding differs')
    require(protocol['warmups']==2 and protocol['repeats']==5 and protocol['batch_sizes']==[1,1000] and protocol['cpu_threads']==10,'Serving timing recipe differs')
    require(protocol['training_dataset_loaded'] is False and protocol['timed_states']==list(ENDPOINTS),'Serving scope differs')
    checked(protocol['checkpoint']['workspace_path'],protocol['checkpoint']['sha256'])
    require(protocol['checkpoint']['sha256']==experiment['checkpoint']['sha256'],'Serving checkpoint differs')
    for file,digest in protocol['source_hashes'].items():checked(file,digest)
    info=json.loads((directory/'run_info.json').read_text())
    require(info['completed'] is True and info['source_protocol_sha256']==sha(run/'protocol.json') and info['serving_protocol_sha256']==sha(directory/'protocol.json'),'Serving process info differs')
    require(info['actual_loaded_checkpoint']['sha256']==experiment['checkpoint']['sha256'],'Actual serving checkpoint differs')
    expected_records={r['condition_key']:r for r in experiment['conditions']}
    require(len(protocol['conditions'])==n and {r['condition_key'] for r in protocol['conditions']}==set(expected_records),'Serving condition grid differs')
    require({p.stem for p in (directory/'conditions').glob('*.json')}==set(expected_records),'Unexpected serving condition files')
    timing=[];serving=[];removal=[];max_probe=0.;max_remove=0.;hashes={}
    for record in protocol['conditions']:
        key=record['condition_key'];base=expected_records[key]
        for field,value in base.items(): require(record[field]==value,'Serving preparation binding differs')
        source=checked(record['condition_file'],record['condition_sha256'],run)
        path=directory/'conditions'/(key+'.json');r=json.loads(path.read_text());hashes[key]=sha(path)
        require(r['passed'] is True and r['fresh_process'] is True and r['training_dataset_loaded'] is False,'Fresh verification scope failed')
        require(r['source_condition_sha256']==sha(source) and r['serving_protocol_sha256']==sha(directory/'protocol.json'),'Fresh condition evidence changed')
        for field in ('condition_key','cohort','dataset','seed','order'):require(r[field]==record[field],'Fresh record identity differs')
        fixture_path=checked(base['fixture_file'],base['fixture_sha256'],run);fixture=pickle.loads(fixture_path.read_bytes())
        require(set(fixture)=={'raw_test_frame','y_test'},'Serving loaded a fixture with training data')
        raw=fixture['raw_test_frame'];require(r['probe_raw_frame_sha256']==frame_hash(raw.iloc[:32]),'Fresh held-out probe frame differs')
        expected_probe=set(itertools.product(STATES,OBJECTIVES,MODES))
        observed_probe=[tuple(p[k] for k in ('state_key','objective','mode')) for p in r['probe_parity']]
        require(len(observed_probe)==40 and set(observed_probe)==expected_probe,'Fresh probe grid differs')
        for p in r['probe_parity']:
            require(np.isfinite(p['max_logprob_error']) and 0<=p['max_logprob_error']<=1e-6,'Fresh prediction tolerance failed')
            max_probe=max(max_probe,p['max_logprob_error'])
        observed_remove=[(p['objective'],p['mode']) for p in r['removal_parity']]
        require(len(observed_remove)==8 and set(observed_remove)==set(itertools.product(OBJECTIVES,MODES)),'Removal probe grid differs')
        for p in r['removal_parity']:
            require(np.isfinite(p['max_logprob_error']) and 0<=p['max_logprob_error']<=1e-6,'Removal prediction tolerance failed')
            max_remove=max(max_remove,p['max_logprob_error'])
        expected_times=set(itertools.product(ENDPOINTS,OBJECTIVES,('root512','full_union'),(1,1000)))
        observed_times=[tuple(t[k] for k in ('state_key','objective','mode','batch_size')) for t in r['serving']]
        require(len(observed_times)==16 and set(observed_times)==expected_times,'Serving time grid differs')
        require(len(r['removal'])==4 and {(t['objective'],t['mode']) for t in r['removal']}==set(itertools.product(OBJECTIVES,('root512','full_union'))),'Removal time grid differs')
        for operation,rows in [('serving',r['serving']),('removal',r['removal'])]:
            for row in rows:
                for field in ('cohort','dataset','seed','order'):require(row[field]==record[field],'Timing condition identity differs')
                values=row['samples_seconds'];require(len(values)==5 and np.isfinite(values).all() and np.all(np.asarray(values)>0),'Invalid timing samples')
                require(abs(float(np.median(values))-row['median_seconds'])<1e-12,'Reported timing median differs')
                if operation=='serving':
                    size=row['batch_size'];query=raw.iloc[np.arange(size)%len(raw)]
                    require(row['raw_query_frame_sha256']==frame_hash(query) and row['n_query_rows']==size and row['n_unique_source_rows']==min(size,len(raw)),'Timed raw query panel differs')
                    serving.append(row)
                else:
                    require(len(row['peak_extra_allocated_bytes'])==5 and all(isinstance(x,int) and x>=0 for x in row['peak_extra_allocated_bytes']),'Invalid removal allocation diagnostics')
                    removal.append(row)
                for repeat,seconds in enumerate(values):
                    timing.append({**{k:row.get(k) for k in ('cohort','dataset','seed','order','state_key','objective','mode','batch_size')},'operation':operation,'repeat':repeat,'seconds':seconds})
    require(max_probe==completion['max_probe_error'] and max_remove==completion['max_removal_probe_error'],'Aggregate parity maxima differ')
    csv=pd.read_csv(directory/'timing_raw.csv',float_precision='round_trip').to_dict('records')
    require(len(csv)==len(timing)==n*100,'Raw timing row count differs')
    def timing_key(r):
        values=[]
        for k in ('cohort','dataset','seed','order','state_key','objective','mode','batch_size','operation','repeat'):
            v=r.get(k);values.append(None if pd.isna(v) else v)
        return tuple(values)
    expected={timing_key(r):r['seconds'] for r in timing};require(len(expected)==len(timing),'Duplicated raw timing identities')
    observed={timing_key(r):r['seconds'] for r in csv};require(len(observed)==len(csv) and set(observed)==set(expected),'Timing CSV identities differ')
    max_csv=max(abs(observed[k]-v) for k,v in expected.items());require(max_csv<1e-12,'Timing CSV differs from sample ledgers')
    report={'passed':True,'conditions':n,'serving_calls':80*n,'removal_calls':20*n,'probe_checks':40*n,'removal_probe_checks':8*n,
        'max_probe_error':max_probe,'max_removal_probe_error':max_remove,'max_timing_csv_error':max_csv,
        'condition_sha256':hashes,'serving_protocol_sha256':sha(directory/'protocol.json'),
        'serving_completion_sha256':sha(directory/'completion.json'),'timing_raw_sha256':sha(directory/'timing_raw.csv')}
    if compare_summary:
        require(experiment['smoke'] is False,'Smoke cost summary is not scientific evidence')
        summary=json.loads((run/'analysis/cost_summary.json').read_text());require(summary['source_timing_sha256']==sha(directory/'timing_raw.csv'),'Cost summary source differs')
        frame=pd.read_csv(run/'results.csv',float_precision='round_trip');frame['mode']=[f'root{int(k)}' if rep=='root' else 'full_union' for rep,k in zip(frame.representation,frame.k)]
        endpoint=frame[frame.state_key.isin(ENDPOINTS)&frame['mode'].isin(('root512','full_union'))]
        keys=['cohort','order','state_key','objective','mode'];expected_cost={}
        fields=['total_task_state_bytes','serialized_artifact_bytes','retained_raw_bytes','serving_context_rows','leaf_construction_seconds','assembly_seconds','update_seconds']
        st=pd.DataFrame(serving);rm=pd.DataFrame(removal)
        for identity,rows in endpoint.groupby(keys):
            record=dict(zip(keys,identity));record.update({k:float(np.median(rows[k])) for k in fields})
            sub=st.copy();dele=rm.copy()
            for k,v in zip(keys,identity):
                sub=sub[sub[k]==v]
                if k!='state_key':dele=dele[dele[k]==v]
            for size in (1,1000):record[f'batch{size}_seconds']=float(np.median(sub[sub.batch_size==size].median_seconds))
            record['repeated_removal_seconds']=float(np.median(dele.median_seconds));expected_cost[identity]=record
        require(len(summary['rows'])==len(expected_cost)==32,'Cost summary row grid differs')
        max_error=0.
        for row in summary['rows']:
            identity=tuple(row[k] for k in keys);require(identity in expected_cost,'Unexpected cost summary row')
            for k,v in expected_cost[identity].items():
                if isinstance(v,str):require(row[k]==v,'Cost summary identity differs')
                else:
                    error=abs(v-row[k]);require(error<1e-10*max(1.,abs(v)),'Cost summary statistic differs: '+k);max_error=max(max_error,error)
        report.update(cost_summary_rows_checked=32,max_cost_summary_error=max_error,cost_summary_sha256=sha(run/'analysis/cost_summary.json'))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--quality-only',action='store_true');parser.add_argument('--serving-only',action='store_true')
    args=parser.parse_args();require(not(args.quality_only and args.serving_only),'Choose at most one partial scope')
    run=args.run_dir.resolve();protocol=json.loads((run/'protocol.json').read_text())
    result={'version':'independent-encoded-selection-reports-audit-v1','protocol_id':protocol['protocol_id'],
        'auditor_sha256':sha(__file__),'smoke':protocol['smoke'],'passed':True}
    if not args.serving_only:result['quality']=quality_audit(run)
    if not args.quality_only:result['serving']=cost_audit(run,compare_summary=not args.serving_only)
    suffix='_quality' if args.quality_only else '_serving' if args.serving_only else ''
    output=run/f'independent_reports{suffix}_audit.json';output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('PASS',output)


if __name__=='__main__':main()
