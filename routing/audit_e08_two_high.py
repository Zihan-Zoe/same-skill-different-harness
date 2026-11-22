"""Replay nine-action training membership, decisions, costs and both-High CIs."""
import json
import numpy as np
from paper_router.code import e08 as e, e08_two_high as h, e08_high_candidate as old
from paper_router.code.e03_statistics import paired_difference


def run():
    summary=e.io.read(h.D/'summary.json');manifest=e.io.read(h.D/'frozen_manifest.json');cfg=e.io.read(h.D/'protocol.json')
    for path,sha in {**manifest['bindings'],**cfg['code_sha256']}.items():assert e.io.sha((e.ROOT/path).read_bytes())==sha
    actions=e.io.read(h.D/'candidate_manifest.json')['actions'];assert len(actions)==9 and all(a in actions for a in h.HIGHS)
    portfolios,bank,strata,_=e.load_inputs();ps=[p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in summary['benchmarks']]
    high=e.io.read(h.D/'private/high.json')
    for a in high:
        for split in high[a]:
            for entry in high[a][split].values():
                for r in entry['records']:assert e.io.sha((e.ROOT/r['source']).read_bytes())==r['sha256']
    data={split:{p['manifest']['benchmark']:h.matrix(p,bank,high,split,actions) for p in ps} for split in ('train','validation')}
    oldactions=e.io.read(old.D/'candidate_manifest.json')['actions'];indices=[actions.index(a) for a in oldactions]
    for split in ('train','validation'):
        oldhigh=e.io.read(old.D/f'private/high_{split}.json')
        for p in ps:
            prior=old.matrix(p,bank,oldhigh,split,oldactions);now=data[split][p['manifest']['benchmark']]
            assert prior['tasks']==now['tasks'] and prior['groups']==now['groups']
            assert np.allclose(prior['quality'],now['quality'][:,indices]) and np.allclose(prior['tokens'],now['tokens'][:,indices],equal_nan=True)
    rows=e.io.read(h.D/'performance.json');cc=e.io.read(h.D/'contrasts.json');av=e.io.read(h.D/'availability.json');roster=e.io.read(e.CODE/'comparison_strategies_v2.json');count=0;cis=0
    for b,target in data['validation'].items():
        fam=e.family(b);folder=h.D/'private'/e.io.key(fam);fit=e.io.read(folder/'fit.json');f=e.io.read(folder/(e.io.key(b)+'_decisions.json'))
        source=old.join([v for bb,v in data['train'].items() if e.family(bb)!=fam])
        assert fit['source_tasks']==source['tasks'] and fit['source_groups']==source['groups']
        assert fam not in fit['source_families'] and not set(source['groups'])&set(target['groups'])
        assert fit['preference']==e.learn.preference(source['quality'],actions)
        assert next(s['choice'] for s in fit['specs'] if s['policy']=='best_fixed')==fit['preference'][0]
        assert e.serial(old.decisions(fit,target,actions)[0])==f['decisions']
        perturbed=dict(target,quality=np.zeros_like(target['quality']),tokens=np.zeros_like(target['tokens']),base=dict(target['base'],quality=np.zeros_like(target['base']['quality']),tokens=np.zeros_like(target['base']['tokens'])))
        assert e.serial(old.decisions(fit,perturbed,actions)[0])==f['decisions']
        assert {r['id'] for r in roster['strategies']}<={r['policy'].split('::')[0] for r in av if r['benchmark']==b}
        estimated,fills=h.estimate_costs(target,high,b,actions);y=target['quality'];c=target['tokens'];n=len(y)
        for r in [r for r in rows if r['benchmark']==b]:
            policy=r['policy']
            if policy=='observed_oracle':
                choice=y.argmax(axis=1);q=y.max(axis=1);t=c[np.arange(n),choice];est=estimated[np.arange(n),choice]
            else:
                d=f['decisions'][policy]
                if 'external_action' in d:
                    j=target['base']['actions'].index(d['external_action']);q=target['base']['quality'][:,j];t=target['base']['tokens'][:,j];est=t
                elif 'weights' in d:
                    assert np.allclose(d['weights'],np.ones(9)/9);q=y.mean(axis=1);t=c.mean(axis=1);est=estimated.mean(axis=1)
                else:
                    choice=np.asarray(d['choices'],int);q=y[np.arange(n),choice];t=c[np.arange(n),choice];est=estimated[np.arange(n),choice]
            ix=np.arange(n) if r['subgroup']=='all' else np.asarray([i for i,tid in enumerate(target['base']['tasks']) if strata[tid]==r['subgroup']])
            groups=[target['groups'][i] for i in ix];assert r['tasks']==len(ix) and np.isclose(r['performance'],100*q[ix].mean())
            for key,arr in [('mean_tokens',t),('estimated_mean_tokens',est)]:assert (r[key] is None and not np.isfinite(arr[ix]).all()) or np.isclose(r[key],arr[ix].mean())
            assert r['known_token_tasks']==int(np.isfinite(t[ix]).sum())
            for label,action in h.BASELINES.items():
                j=actions.index(action)
                for metric,values in [('performance_pp',100*(q[ix]-y[ix,j])),('tokens',t[ix]-c[ix,j]),('estimated_tokens',est[ix]-estimated[ix,j])]:
                    matches=[z for z in cc if z['benchmark']==b and z['subgroup']==r['subgroup'] and z['policy']==policy and z['baseline']==label and z['metric']==metric]
                    if not np.isfinite(values).all():assert not matches;continue
                    assert len(matches)==1;expected=paired_difference(values,groups)
                    for key,value in expected.items():assert np.isclose(matches[0][key],value)
                    cis+=1
            count+=1
    out=dict(status='passed',benchmarks=len(ps),metric_rows_replayed=count,contrasts_replayed=cis,original_eight_action_inputs_unchanged=True,source_groups_and_choices_replayed=True,DEV_label_cost_perturbation_invariant=True,all14_plus_trace_high_present=True,original_data_hashes_verified=True,final_TEST_evaluated=False)
    e.save(h.D/'validation.json',out);print(json.dumps(out))

if __name__=='__main__':run()
