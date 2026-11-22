"""Synthetic E04 pipeline contracts; no benchmark data or model execution."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code import e04
from paper_router.code.e04_baselines import plan_fixed, quality_or_resource
from paper_router.code.e04_inputs import partition, restriction_masks
from paper_router.code.e04_learning import fit_bundle
from paper_router.code.task_router import route


ROSTER = json.loads((Path(__file__).parent/'comparison_strategies_v2.json').read_text())


def action_set(models=('Qwen',), sweep=False):
    actions = []
    for model in models:
        for harness in ('H1','H2'):
            for skill in ('no_skill','direct_synthesis','skillopt','trace2skill'):
                for budget in (('Low','Medium','High') if sweep else ('Default',)):
                    actions.append('|'.join((model,harness,skill,budget)))
        if not sweep:
            actions.extend('|'.join((model,'H3',skill,'Default')) for skill in ('no_skill','skillopt'))
    actions.sort()
    return actions,{a:dict(zip(('model','harness','skill','budget'),a.split('|'))) for a in actions}


def synthetic_portfolio(models=('Qwen',),sweep=False):
    actions,factors = action_set(models,sweep)
    rows,bank = [],{}
    for split,n in [('train',12),('validation',4)]:
        for i in range(n):
            task = f'{split}-{i:02}'
            bank['Synthetic',task] = ('short symbolic task ' if i%2 else 'long narrative task '*3)+str(i%3)
            for ai,action in enumerate(actions):
                for repeat in (1,2,3):
                    rows.append(dict(task_id=task,canonical_group=f'{split}-group-{i//2}',split=split,
                        action=action,repeat=repeat,score=float((i+ai+repeat)%3==0),
                        observed_tokens=100.+ai+repeat,observed_calls=2.,**factors[action]))
    return dict(name='qwen_budget__Synthetic' if sweep else 'qwen_main__Synthetic',
        scope='qwen_budget' if sweep else 'qwen_main',rows=rows,
        manifest=dict(name='synthetic',benchmark='Synthetic',actions=actions,
            action_factors=factors,train_tasks=12,validation_tasks=4)),bank


def executable_bundle():
    portfolio,bank = synthetic_portfolio(('Qwen','Sonnet'))
    train = partition(portfolio,bank,'train')
    masks,_ = restriction_masks(train['actions'],train['action_factors'],'cross_model_shared_skills')
    bundle,_ = fit_bundle(train,dict(kernel_lambdas=[10]),masks)
    bundle.update(portfolio='synthetic_cross',benchmark='Synthetic',
        fixed_policies=plan_fixed(train,'cross_model_shared_skills',ROSTER),
        action_catalog={a:dict(action=a,execution_mode='restart',**train['action_factors'][a]) for a in train['actions']})
    return bundle


class BaselineAndResourceTests(unittest.TestCase):
    def test_fixed_controls_reselect_using_training_only_and_harness_mask(self):
        portfolio,bank = synthetic_portfolio()
        train = partition(portfolio,bank,'train')
        train['quality'][:] = 0.1
        h2 = next(i for i,a in enumerate(train['actions']) if '|H2|skillopt|' in a)
        h3 = next(i for i,a in enumerate(train['actions']) if '|H3|skillopt|' in a)
        train['quality'][:,h2] = .7
        train['quality'][:,h3] = .9
        train['validation_quality'] = object()  # not a legitimate selection input
        plans = plan_fixed(train,'qwen_main',ROSTER)
        by_name = {p['policy']:p for p in plans}
        self.assertEqual(by_name['best_fixed']['choice'],h3)
        self.assertEqual(by_name['best_fixed_h1_h2']['choice'],h2)
        changed = copy.deepcopy(portfolio)
        for row in changed['rows']:
            if row['split']=='validation':row['score']=1-row['score']
        unchanged = partition(changed,bank,'train')
        unchanged['quality'] = train['quality'].copy()
        self.assertEqual(plans,plan_fixed(unchanged,'qwen_main',ROSTER))
        train['quality'][:,h3] = 0
        updated = {p['policy']:p for p in plan_fixed(train,'qwen_main',ROSTER)}
        self.assertEqual(updated['best_fixed']['choice'],h2)

    def test_default_is_never_aliased_to_sweep_budgets(self):
        portfolio,bank = synthetic_portfolio()
        train = partition(portfolio,bank,'train')
        plans = {p['policy']:p for p in plan_fixed(train,'qwen_main',ROSTER)}
        self.assertEqual(plans['always_hybrid_max_budget']['status'],'unavailable')
        self.assertEqual(plans['simple_fixed_low_budget']['status'],'unavailable')
        self.assertEqual(plans['simple_fixed']['requested']['budget'],'Default')
        portfolio,bank = synthetic_portfolio(sweep=True)
        train = partition(portfolio,bank,'train')
        plans = {p['policy']:p for p in plan_fixed(train,'qwen_budget',ROSTER)}
        self.assertEqual(plans['simple_fixed']['requested']['budget'],'Medium')
        self.assertEqual(plans['always_hybrid']['requested']['budget'],'Medium')
        self.assertEqual(plans['always_hybrid_max_budget']['requested']['budget'],'High')
        self.assertEqual(plans['no_skill_h3']['status'],'unavailable')
        self.assertEqual(plans['skillopt_h3']['status'],'unavailable')

    def test_restriction_anchor_and_single_component_masks_ignore_outcomes(self):
        actions,factors = action_set(('Qwen','Sonnet'))
        masks,anchor = restriction_masks(actions,factors,'cross_model_shared_skills')
        self.assertEqual([actions[i] for i in masks['model_only']],
            ['Qwen|H1|no_skill|Default','Sonnet|H1|no_skill|Default'])
        self.assertEqual(len(masks['budget_only']),1)
        self.assertIn(actions.index('Qwen|H3|no_skill|Default'),masks['harness_only'])
        self.assertNotIn(actions.index('Qwen|H2|skillopt|Default'),masks['no_hybrid'])
        self.assertNotIn(actions.index('Sonnet|H2|no_skill|Default'),masks['no_hybrid'])
        for i in masks['no_hybrid']:
            self.assertLessEqual(sum(factors[actions[i]][key]!=value for key,value in anchor.items()),1)
        actions,factors = action_set(sweep=True)
        masks,anchor = restriction_masks(actions,factors,'qwen_budget')
        self.assertEqual({factors[actions[i]]['budget'] for i in masks['budget_only']},{'Low','Medium','High'})
        absent = [a for a in actions if a!='Qwen|H1|no_skill|Medium']
        with self.assertRaises(ValueError):restriction_masks(absent,factors,'qwen_budget')

    def test_one_missing_repeat_invalidates_mean_tokens_without_zero_imputation(self):
        portfolio,bank = synthetic_portfolio()
        first,second = portfolio['manifest']['actions'][:2]
        for row in portfolio['rows']:
            if row['split']=='train' and row['task_id']=='train-00':
                if row['action']==first and row['repeat']==2:row['observed_tokens']=None
                if row['action']==second:row['observed_tokens']=0
        train = partition(portfolio,bank,'train')
        self.assertTrue(np.isnan(train['tokens'][0,0]))
        self.assertEqual(train['tokens'][0,1],0)
        self.assertTrue(np.isfinite(train['quality']).all())
        self.assertTrue(np.isfinite(train['calls']).all())
        maximum = next(p for p in plan_fixed(train,'qwen_main',ROSTER) if p['policy']=='max_train_observed_tokens_fixed')
        self.assertEqual(maximum['status'],'unavailable')
        self.assertIsNone(maximum['choice'])
        portfolio['rows'] = [r for r in portfolio['rows'] if not (
            r['task_id']=='train-00' and r['action']==first and r['repeat']==3)]
        with self.assertRaises(ValueError):partition(portfolio,bank,'train')

    def test_unselected_missing_costs_do_not_spread_but_used_missing_costs_remain_nan(self):
        values = np.asarray([[7,np.nan],[np.nan,9.]])
        np.testing.assert_array_equal(quality_or_resource(values,choices=[0,1]),[7,9])
        mixed = quality_or_resource(values,weights=[1.,0.])
        self.assertEqual(mixed[0],7)
        self.assertTrue(np.isnan(mixed[1]))
        self.assertTrue(np.isnan(quality_or_resource(values,weights=[.5,.5])).all())


class PublicRoutingTests(unittest.TestCase):
    def test_serialized_router_selects_legal_new_text_action_and_accepts_degenerate(self):
        bundle = json.loads(json.dumps(executable_bundle(),allow_nan=False))
        for policy in ('generic_task_only','joint','length_rule','budget_only'):
            prediction = route(bundle,'A completely new question without any outcome.',policy)
            self.assertEqual(prediction['target_calls'],0)
            self.assertEqual(prediction['execution_mode'],'restart')
            self.assertIn(prediction['selected_action']['action'],bundle['actions'])
            json.dumps(prediction,allow_nan=False)
        self.assertEqual(bundle['policies']['budget_only']['status'],'degenerate')

    def test_per_model_fixed_recipe_requires_disambiguation(self):
        bundle = executable_bundle()
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            route(bundle,'new text','simple_fixed')
        chosen = route(bundle,'new text','simple_fixed',fixed_model='Sonnet')
        self.assertEqual(chosen['selected_action']['action'],'Sonnet|H1|no_skill|Default')
        with self.assertRaises(ValueError):route(bundle,'new text','always_hybrid_max_budget',fixed_model='Qwen')
        with self.assertRaises(ValueError):route(bundle,'new text','missing_policy')
        with self.assertRaises(ValueError):route(bundle,'   ','generic_task_only')

    def test_uniform_output_is_distribution_without_post_outcome_selection(self):
        bundle = executable_bundle()
        answer = route(bundle,'new task','uniform_random')
        self.assertNotIn('selected_action',answer)
        self.assertEqual(len(answer['action_distribution']),len(bundle['actions']))
        self.assertAlmostEqual(sum(r['probability'] for r in answer['action_distribution']),1.)


class OrchestrationFreezeTests(unittest.TestCase):
    def test_livemath_resource_predictions_use_subgroup_task_indices(self):
        portfolio,bank = synthetic_portfolio()
        portfolio['name']='qwen_main__LiveMath'
        portfolio['manifest']['benchmark']='LiveMath'
        bank={('LiveMath',task):text for (_,task),text in bank.items()}
        strata={f'validation-{i:02}':'meta' if i<2 else 'non_meta' for i in range(4)}
        protocol=dict(version='synthetic-subgroup-test',date='synthetic',expected_portfolios=1,
            settings=dict(hash_dimensions=64,ridge_lambda=10.,tie_atol=1e-12,seed=42,cv_folds=3,
                kernel_lambdas=[10.],length_quantiles=[.5],length_min_leaf=2,
                utility_lambdas=[0.],bootstrap_samples=30,bootstrap_seed=42,repeats=[1,2,3]))
        with tempfile.TemporaryDirectory(prefix='.e04-subgroup-test-',dir=e04.RESULTS_DIR) as tmp:
            dest=Path(tmp)
            protocol_path=dest/'protocol.json';protocol_path.write_text(json.dumps(protocol))
            catalog={a:dict(action=a,skill_artifact_status='verified') for a in portfolio['manifest']['actions']}
            predict_real=e04.predict_resource_policies
            def different_predicted_costs(*args):
                prediction=predict_real(*args)
                for record in prediction['policies'].values():
                    if record['status']=='available':
                        # These pre-scoring predictions deliberately separate the
                        # two public-choice strata. Choices remain the real fit's.
                        record['predicted_tokens']=[10.,20.,70.,90.]
                return prediction
            with patch.object(e04,'DEST',dest),patch.object(e04,'PROTOCOL',protocol_path),\
                 patch.object(e04,'load_inputs',return_value=([portfolio],bank,strata,dict(source_sha256={}))),\
                 patch.object(e04,'historical_snapshot',return_value={'synthetic_old_result':'unchanged'}),\
                 patch.object(e04,'candidate_catalog',return_value=catalog),\
                 patch.object(e04,'predict_resource_policies',side_effect=different_predicted_costs),\
                 patch.dict(os.environ,{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}),\
                 contextlib.redirect_stdout(io.StringIO()):
                e04.run()
            with (dest/'resource_summary.csv').open() as stream:
                rows=[r for r in csv.DictReader(stream) if r['policy']=='token_utility_0']
            by_group={row['subgroup']:row for row in rows}
            self.assertEqual(set(by_group),{'all','meta','non_meta'})
            for subgroup,expected in [('all',47.5),('meta',15.),('non_meta',80.)]:
                self.assertEqual(float(by_group[subgroup]['predicted_mean_tokens']),expected)

    def test_all_fits_and_selections_precede_validation_scoring_and_all_roster_rows_exist(self):
        portfolio,bank = synthetic_portfolio()
        protocol = dict(version='synthetic-test',date='synthetic',expected_portfolios=1,
            settings=dict(hash_dimensions=64,ridge_lambda=10.,tie_atol=1e-12,seed=42,cv_folds=3,
                kernel_lambdas=[10.],length_quantiles=[.5],length_min_leaf=2,
                utility_lambdas=[0.],bootstrap_samples=30,bootstrap_seed=42,repeats=[1,2,3]))
        with tempfile.TemporaryDirectory(prefix='.e04-pipeline-test-',dir=e04.RESULTS_DIR) as tmp:
            dest = Path(tmp)
            protocol_path=dest/'protocol.json';protocol_path.write_text(json.dumps(protocol))
            audit=dict(source_sha256={'synthetic':'not-a-real-source'})
            catalog={a:dict(action=a,skill_artifact_status='verified') for a in portfolio['manifest']['actions']}
            fit_real,summarize_real,evaluate_real=e04.fit_bundle,e04.summarize_policy,e04.evaluate_resources
            stages=[]
            def fit_train_only(train,*args):
                self.assertTrue(all(t.startswith('train-') for t in train['tasks']))
                self.assertFalse((dest/'selection_manifest.json').exists())
                stages.append('fit')
                return fit_real(train,*args)
            def require_frozen():
                self.assertTrue((dest/'fit_manifest.json').is_file())
                self.assertTrue((dest/'selection_manifest.json').is_file())
                manifest=json.loads((dest/'selection_manifest.json').read_text())
                self.assertTrue(manifest['frozen_before_scoring'])
                for frozen in manifest['selections']:
                    self.assertTrue((e04.ROOT/frozen['path']).is_file())
                stages.append('score')
            def summarize(*args):
                require_frozen()
                return summarize_real(*args)
            def evaluate(*args):
                require_frozen()
                return evaluate_real(*args)
            with patch.object(e04,'DEST',dest),patch.object(e04,'PROTOCOL',protocol_path),\
                 patch.object(e04,'load_inputs',return_value=([portfolio],bank,{},audit)),\
                 patch.object(e04,'historical_snapshot',return_value={'synthetic_old_result':'unchanged'}),\
                 patch.object(e04,'candidate_catalog',return_value=catalog),\
                 patch.object(e04,'fit_bundle',side_effect=fit_train_only),\
                 patch.object(e04,'summarize_policy',side_effect=summarize),\
                 patch.object(e04,'evaluate_resources',side_effect=evaluate),\
                 patch.dict(os.environ,{'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}),\
                 contextlib.redirect_stdout(io.StringIO()):
                summary=e04.run()
            self.assertEqual(stages[0],'fit')
            self.assertTrue(all(stage=='score' for stage in stages[1:]))
            self.assertEqual(summary['required_availability_rows'],14)
            self.assertTrue(summary['parent_results_unchanged'])
            with (dest/'availability.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual({r['policy'] for r in rows},{r['id'] for r in ROSTER['strategies']})
            with (dest/'policy_summary.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            degenerate=next(r for r in rows if r['policy']=='budget_only')
            self.assertEqual(degenerate['status'],'degenerate')
            self.assertNotEqual(degenerate['quality'],'')


if __name__=='__main__':
    unittest.main()
