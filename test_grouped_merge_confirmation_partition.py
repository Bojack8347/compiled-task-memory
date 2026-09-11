"""CPU checks against the independently locked real-data group partitions."""
from __future__ import annotations

import copy
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np

from grouped_merge_confirmation_partition import (
    load_locked_candidates, partition_for_dataset, position_sha256, resolve,
)


class NoTestLabels:
    def __init__(self,bundle):
        for field in ('name','source','raw_X_train','raw_X_test','y_train'):
            setattr(self,field,getattr(bundle,field))

    @property
    def y_test(self):
        raise AssertionError('Partition construction must not inspect test labels')


def expect_rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Changed locked input was accepted')


def main():
    manifest=load_locked_candidates();evaluated=0;seen_orders=set()
    # Cache deserialization is allowed, but preprocessing/model fitting is not.
    with patch('frame_preprocessing.FramePreprocessor.fit',side_effect=AssertionError('No fitting permitted')):
        for record in manifest['candidate_records']:
            reference=pickle.loads(resolve(record['cache_path']).read_bytes())
            bundle=NoTestLabels(reference)
            for seed in (41,42,43):
                cal,blocks,quarantine,provenance=partition_for_dataset(bundle,record,seed,'grouped')
                ical,iblocks,iquarantine,ip=partition_for_dataset(bundle,record,seed,'iid')
                replay=partition_for_dataset(bundle,record,seed,'grouped')
                assert np.array_equal(cal,record['calibration_positions'])
                assert position_sha256(cal)==record['calibration_position_sha256']
                assert np.array_equal(cal,ical) and np.array_equal(quarantine,iquarantine)
                assert len(cal)==512 and len(quarantine)==record['quarantined_calibration_group_rows']
                permutation=provenance['reference_block_order'];seen_orders.add(tuple(permutation))
                assert sorted(permutation)==list(range(4))
                assert [position_sha256(block) for block in blocks]==[record['leaf_position_sha256'][i] for i in permutation]
                assert [len(block) for block in blocks]==[record['leaf_rows'][i] for i in permutation]
                assert [len(block) for block in iblocks]==[len(block) for block in blocks]
                assert min(map(len,blocks))>=512
                assert np.array_equal(np.sort(np.concatenate(blocks)),np.sort(np.concatenate(iblocks)))
                for current,again in zip(blocks,replay[1]):assert np.array_equal(current,again)
                assert provenance==replay[3]
                assert provenance['retained_pool_positions_sha256']==ip['retained_pool_positions_sha256']
                assert provenance['test_labels_accessed'] is False and provenance['test_rows_used_for_fitting'] is False
                groups=bundle.raw_X_train[record['group_field']].astype(str).to_numpy()
                block_groups=[set(groups[idx]) for idx in blocks]
                for i in range(4):
                    for j in range(i):assert block_groups[i].isdisjoint(block_groups[j])
                calibration_groups=set(groups[np.concatenate([cal,quarantine])])
                assert all(calibration_groups.isdisjoint(group) for group in block_groups)
                for outputs in (blocks,iblocks):
                    all_positions=np.concatenate([cal,quarantine]+outputs)
                    assert np.array_equal(np.sort(all_positions),np.arange(record['n_train']))
                assert provenance['field_metadata']['field']==record['group_field']
                evaluated+=2
            if record['dataset']=='churn':
                changed=copy.copy(bundle);changed.raw_X_train=bundle.raw_X_train.copy()
                column=changed.raw_X_train.columns.get_loc('account_length')
                changed.raw_X_train.iloc[0,column]=changed.raw_X_train.iloc[0,column]+1
                expect_rejected(lambda:partition_for_dataset(changed,record,41,'grouped'))
                changed=copy.copy(bundle);changed.y_train=bundle.y_train.copy();changed.y_train[0]=1-changed.y_train[0]
                expect_rejected(lambda:partition_for_dataset(changed,record,41,'grouped'))
                changed_record=copy.deepcopy(record);changed_record['leaf_rows'][0]+=1
                expect_rejected(lambda:partition_for_dataset(bundle,changed_record,41,'grouped'))
                expect_rejected(lambda:partition_for_dataset(bundle,record,41,'chronological'))
                expect_rejected(lambda:partition_for_dataset(bundle,record,-1,'grouped'))
    assert len(seen_orders)>1
    print(f'PASS: {evaluated} real cached partitions plus deterministic replays; exact manifest hashes, intact groups, matched IID sizes, no test-label access/fitting, and five invalid-input rejections.')


if __name__=='__main__':main()
