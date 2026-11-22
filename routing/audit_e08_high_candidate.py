"""Independent membership, decision and metric replay of the High candidate study."""
import json
import numpy as np
from paper_router.code import e08 as e
from paper_router.code import e08_high_candidate as h
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference


def run():
    summary=e.io.read(h.D/'summary.json');manifest=e.io.read(h.D/'frozen_manifest.json')
    for p,sha in manifest['bindings'].items():assert e.io.sha((e.ROOT/p).read_bytes())==sha
    cfg=e.io.read(h.D/'protocol.json')
    for p,sha in cfg['code_sha256'].items():assert e.io.sha((e.ROOT/p).read_bytes())==sha
    actions=e.io.read(h.D/'candidate_manifest.json')['actions'];assert len(actions)==8 and h.HIGH in actions
    portfolios,bank,strata,_=e.load_inputs();ps=[p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in summary['benchmarks']]
    sources={};data={}
    for split in ('train','validation'):
        high=e.io.read(h.D/f'private/high_{split}.json')
        for b,entry in high.items():
            for r in entry['records']:assert e.io.sha((e.ROOT/r['source']).read_bytes())==r['sha256']
        data[split]={p['manifest']['benchmark']:h.matrix(p,bank,high,split,actions) for p in ps}
    metrics=e.io.read(h.D/'performance.json');contrasts=e.io.read(h.D/'contrasts.json');av=e.io.read(h.D/'availability.json');roster=e.io.read(e.CODE/'comparison_strategies_v2.json')
    count=0;failures=[]
    for b,target in data['validation'].items():
        fam=e.family(b);folder=h.D/'private'/e.io.key(fam);fit=e.io.read(folder/'fit.json');frozen=e.io.read(folder/(e.io.key(b)+'_decisions.json'))
        source=h.join([v for bb,v in data['train'].items() if e.family(bb)!=fam])
        assert fit['source_tasks']==source['tasks'] and fit['source_groups']==source['groups']
        assert fam not in fit['source_families'] and not set(source['groups'])&set(target['groups'])
        assert frozen['tasks']==target['tasks'] and frozen['groups']==target['groups']
        assert np.allclose(source['quality'].mean(axis=0),fit['train_mean_quality'])
        preference=e.learn.preference(source['quality'],actions);assert preference==fit['preference']
        fixed=next(s for s in fit['specs'] if s['policy']=='best_fixed');assert fixed['choice']==preference[0]
        decisions,_=h.decisions(fit,target,actions);assert e.serial(decisions)==frozen['decisions']
        # Scores and costs cannot influence task-text choices, including fixed controls.
        perturbed=dict(target,quality=np.zeros_like(target['quality']),tokens=np.zeros_like(target['tokens']),base=dict(target['base'],quality=np.zeros_like(target['base']['quality']),tokens=np.zeros_like(target['base']['tokens'])))
        changed,_=h.decisions(fit,perturbed,actions);assert e.serial(changed)==frozen['decisions']
        observed={a['policy'].split('::')[0] for a in av if a['benchmark']==b};assert {r['id'] for r in roster['strategies']}<=observed
        y=target['quality'];c=target['tokens'];hi=actions.index(h.HIGH);n=len(y)
        for r in [r for r in metrics if r['benchmark']==b]:
            policy=r['policy']
            if policy=='observed_oracle':
                choices=y.argmax(axis=1);q=y.max(axis=1);tok=c[np.arange(n),choices]
            else:
                d=frozen['decisions'][policy]
                if 'weights' in d:
                    assert np.allclose(d['weights'],np.full(8,1/8));q=y.mean(axis=1);tok=c.mean(axis=1)
                elif 'external_action' in d:
                    j=target['base']['actions'].index(d['external_action']);q=target['base']['quality'][:,j];tok=target['base']['tokens'][:,j]
                else:
                    choices=np.asarray(d['choices'],int);q=y[np.arange(n),choices];tok=c[np.arange(n),choices]
            ix=np.arange(n) if r['subgroup']=='all' else np.asarray([i for i,t in enumerate(target['base']['tasks']) if strata[t]==r['subgroup']])
            assert r['tasks']==len(ix) and np.isclose(r['performance'],100*q[ix].mean())
            known=np.isfinite(tok[ix]);assert r['known_token_tasks']==int(known.sum())
            assert (r['mean_tokens'] is None and not known.all()) or np.isclose(r['mean_tokens'],tok[ix].mean())
            expected=paired_difference(100*(q[ix]-y[ix,hi]),[target['groups'][i] for i in ix])
            actual=next(c for c in contrasts if c['benchmark']==b and c['subgroup']==r['subgroup'] and c['policy']==policy and c['metric']=='performance_pp')
            for key in expected:assert np.isclose(expected[key],actual[key])
            count+=1
    result=dict(status='passed',benchmarks=len(ps),metric_rows_replayed=count,source_memberships_verified=True,all_frozen_choices_replayed=True,DEV_label_cost_perturbation_invariant=True,all14_roster_present=True,source_high_hashes_verified=True,final_TEST_evaluated=False)
    e.save(h.D/'validation.json',result);print(json.dumps(result))

if __name__=='__main__':run()
