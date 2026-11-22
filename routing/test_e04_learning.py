"""Behavioral checks on synthetic TRAIN data only; no benchmark/model access."""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import action_bases, fit_ridge
from paper_router.code.e04_learning import (
    fit_bundle, fit_kernel, group_folds, predict_kernel, predict_quality, select_actions,
)


def training(n=24):
    actions = ['m|H1|no_skill|Default','m|H1|skillopt|Default',
               'm|H2|no_skill|Default','m|H2|skillopt|Default']
    factors = {action:dict(zip(('model','harness','skill','budget'),action.split('|')))
               for action in actions}
    rng = np.random.default_rng(11)
    return dict(actions=actions,action_factors=factors,tasks=[f'synthetic-{i}' for i in range(n)],
        groups=[f'group-{i//2:02}' for i in range(n)],
        texts=[('short algebra ' if i%2 else 'long narrative geometry '*4)+str(i%5) for i in range(n)],
        quality=rng.integers(0,4,size=(n,4))/3,tokens=np.full((n,4),np.nan))


MASKS = dict(model_only=[0],harness_only=[0,2],budget_only=[],no_hybrid=[0,1,2])


class GroupAndLeakageTests(unittest.TestCase):
    def test_group_folds_cover_each_task_once_without_sibling_leakage(self):
        groups = ['a','b','a','c','b','d','e','e','e','f']
        folds = group_folds(groups,5,42)
        counts = np.zeros(len(groups),dtype=int)
        self.assertEqual(len(folds),5)
        for inner,held in folds:
            self.assertFalse({groups[i] for i in inner} & {groups[i] for i in held})
            self.assertEqual(set(inner)|set(held),set(range(len(groups))))
            counts[held] += 1
        np.testing.assert_array_equal(counts,np.ones(len(groups)))
        self.assertEqual([(a.tolist(),b.tolist()) for a,b in folds],
                         [(a.tolist(),b.tolist()) for a,b in group_folds(groups,5,42)])

    def test_oof_predictions_use_only_inner_training_scaling_targets_and_offset(self):
        train = training()
        # An extreme heldout text must not enter its model's feature scaler.
        train['texts'][0] = 'z'*2000
        bundle,_ = fit_bundle(train,{'kernel_lambdas':[10]},MASKS)
        x = vectorize(train['texts'],64)
        for inner,held in group_folds(train['groups'],5,42):
            independent = fit_kernel(x[inner],train['quality'][inner],10)
            expected = predict_kernel(independent,x[held])
            np.testing.assert_allclose(np.asarray(bundle['task_only_oof_quality'])[held],expected,atol=1e-13)
        _,held = group_folds(train['groups'],5,42)[0]
        changed = copy.deepcopy(train)
        changed['quality'][held] = 1-changed['quality'][held]
        other,_ = fit_bundle(changed,{'kernel_lambdas':[10]},MASKS)
        np.testing.assert_allclose(np.asarray(bundle['task_only_oof_quality'])[held],
            np.asarray(other['task_only_oof_quality'])[held],atol=1e-13)

    def test_new_text_and_external_label_mutations_cannot_modify_frozen_fit(self):
        train = training()
        class ForbiddenLabels:
            def __array__(self,*args,**kwargs):
                raise AssertionError('External validation labels were inspected')
        train['validation_quality'] = ForbiddenLabels()
        bundle,_ = fit_bundle(train,{},MASKS)
        before = json.dumps(bundle,sort_keys=True,allow_nan=False)
        select_actions(bundle,['new question','entirely unseen input '*100],'generic_task_only')
        predict_quality(bundle,['different validation text'],'joint')
        self.assertEqual(before,json.dumps(bundle,sort_keys=True,allow_nan=False))
        changed = dict(train,tasks=['renamed-'+str(i) for i in range(len(train['tasks']))])
        renamed,_ = fit_bundle(changed,{},MASKS)
        self.assertEqual(before,json.dumps(renamed,sort_keys=True,allow_nan=False))


class FittedSelectionTests(unittest.TestCase):
    def test_serialized_bundle_selects_legal_actions_for_unseen_texts(self):
        bundle,_ = fit_bundle(training(),{},MASKS)
        restored = json.loads(json.dumps(bundle,allow_nan=False))
        texts = ['brand new symbolic task','new text and metadata', 'a']
        for policy,model in bundle['policies'].items():
            with self.subTest(policy=policy):
                if model['status']=='unavailable':
                    with self.assertRaises(ValueError):
                        select_actions(bundle,texts,policy)
                    continue
                before = select_actions(bundle,texts,policy)
                np.testing.assert_array_equal(before,select_actions(restored,texts,policy))
                self.assertTrue(set(before)<=set(model['action_indices']))
                values = predict_quality(restored,texts,policy)
                self.assertEqual(values.shape,(3,4))
                denied = set(range(4))-set(model['action_indices'])
                if denied:
                    self.assertTrue(np.isneginf(values[:,sorted(denied)]).all())
                self.assertEqual(select_actions(restored,[],policy).shape,(0,))

    def test_restricted_fit_does_not_use_outside_mask_quality_for_tuning_or_parameters(self):
        train = training()
        bundle,rows = fit_bundle(train,{},MASKS)
        changed = copy.deepcopy(train)
        changed['quality'][:,[1,3]] = 1-changed['quality'][:,[1,3]]
        other,other_rows = fit_bundle(changed,{},MASKS)
        self.assertEqual(bundle['policies']['harness_only'],other['policies']['harness_only'])
        self.assertEqual([r for r in rows if r['policy']=='harness_only'],
                         [r for r in other_rows if r['policy']=='harness_only'])

    def test_ties_use_training_lexicographic_order_and_largest_lambda(self):
        train = training()
        train['quality'][:] = [0.5,0.5+5e-14,0.5,0.5]
        bundle,rows = fit_bundle(train,{},dict(no_hybrid=[2,1,0],model_only=[3],budget_only=[]))
        for policy,model in bundle['policies'].items():
            if model['status']=='unavailable':
                continue
            expected = 3 if policy=='model_only' else 0
            np.testing.assert_array_equal(select_actions(bundle,['novel','another new query'],policy),[expected,expected])
        self.assertEqual(bundle['selected_regularization'],100)
        self.assertIsNone(bundle['policies']['length_rule']['threshold'])
        self.assertEqual(bundle['policies']['model_only']['status'],'degenerate')
        self.assertEqual(bundle['policies']['budget_only']['status'],'unavailable')
        self.assertEqual(sum(r['selected'] for r in rows if r['policy']=='generic_task_only'),1)

    def test_changed_candidate_set_is_refitted_and_global_indices_remapped(self):
        train = training()
        train['quality'][:] = [0.1,0.2,0.3,0.9]
        original,_ = fit_bundle(train,{},MASKS)
        changed = copy.deepcopy(train)
        changed['actions'] = train['actions'][:3]
        changed['action_factors'] = {a:train['action_factors'][a] for a in changed['actions']}
        changed['quality'] = train['quality'][:,:3].copy()
        changed['tokens'] = train['tokens'][:,:3].copy()
        refitted,_ = fit_bundle(changed,{},dict(no_hybrid=[0,1,2]))
        self.assertEqual(select_actions(original,['novel'],'generic_task_only').tolist(),[3])
        self.assertEqual(select_actions(refitted,['novel'],'generic_task_only').tolist(),[2])
        self.assertEqual(len(refitted['policies']['joint']['action_basis']),3)
        self.assertEqual(len(original['policies']['joint']['action_basis']),4)

    def test_factor_methods_retain_original_ridge_predictions(self):
        train = training()
        bundle,_ = fit_bundle(train,{},MASKS)
        x = vectorize(train['texts'],64)
        future = vectorize(['new equation with geometry','instruction and schema'],64)
        additive,joint = action_bases(train['actions'],train['action_factors'])
        for policy,basis in [('additive',additive),('joint',joint)]:
            expected = future @ fit_ridge(x,train['quality'],basis,10) @ basis.T
            np.testing.assert_allclose(predict_quality(bundle,['new equation with geometry','instruction and schema'],policy),expected,atol=1e-13)
        self.assertAlmostEqual(bundle['policies']['additive']['effective_df'],
            bundle['policies']['joint_df_matched']['effective_df'],places=10)

    def test_length_rule_learns_training_only_short_long_split(self):
        train = training(60)
        train['texts'] = ['q'*(10 if i<30 else 100) for i in range(60)]
        train['quality'][:] = 0
        train['quality'][:30,0] = 1
        train['quality'][30:,3] = 1
        bundle,rows = fit_bundle(train,{},MASKS)
        self.assertEqual(select_actions(bundle,['q'*5,'q'*150],'length_rule').tolist(),[0,3])
        rule = bundle['policies']['length_rule']
        self.assertEqual(rule['status'],'available')
        self.assertGreaterEqual(rule['threshold'],10)
        self.assertLess(rule['threshold'],100)
        self.assertTrue(any(row['selected'] and row['oof_quality']>0.9 for row in rows if row['policy']=='length_rule'))

    def test_one_group_and_identical_features_have_explicit_constant_fallback(self):
        train = training(8)
        train['groups'] = ['single']*8
        train['texts'] = ['identical']*8
        train['quality'][:] = [0.2,0.7,0.3,0.1]
        bundle,rows = fit_bundle(train,{},MASKS)
        self.assertIsNone(bundle['task_only_oof_quality'])
        self.assertEqual(bundle['selected_regularization'],100)
        self.assertTrue(all(row['oof_quality'] is None for row in rows))
        self.assertIsNone(bundle['policies']['length_rule']['threshold'])
        self.assertEqual(select_actions(bundle,['new'],'generic_task_only').tolist(),[1])
        json.dumps(bundle,allow_nan=False)

    def test_invalid_training_cells_and_masks_are_rejected(self):
        train = training()
        train['quality'][0,0] = np.nan
        with self.assertRaises(ValueError):
            fit_bundle(train,{},MASKS)
        with self.assertRaises(ValueError):
            fit_bundle(training(),{},dict(no_hybrid=[0,0]))
        with self.assertRaises(ValueError):
            fit_bundle(training(),{},dict(no_hybrid=[10]))


if __name__=='__main__':
    unittest.main()
