"""Independent E08 split/selection/resource audit and transfer reports."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code import e08 as e
from paper_router.code import e08_learning as learn
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_statistics import paired_difference

REPORT=e.ROOT/'paper_router/report/E08'
CORE=('shared_k0','shared_k1','generic_task_only','additive','joint','joint_df_matched','uniform_random','best_fixed')


def audit():
    cfg=e.io.read(e.DEST/'protocol.json');manifest=e.io.read(e.DEST/'fit_manifest.json')['cases']
    assert e.io.read(e.DEST/'summary.json')['status']=='completed_offline_development'
    for path,digest in cfg['bindings'].items():assert e.io.sha((e.ROOT/path).read_bytes())==digest,path
    ps,bank,strata,sourceaudit=e.load_inputs()
    probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in e.io.read(e.io.RESULTS_DIR/'E05/probes.json')}
    grouped=defaultdict(list)
    for r in manifest:grouped[r['scenario'],r['family']].append(r)
    decisions=0;refs=0;allrows=[];allcontrasts=[];av=[];membership=[]
    for (scenario,family),entries in grouped.items():
        source=[p for p in ps if p['scope']==scenario and e.family(p['manifest']['benchmark'])!=family]
        train=e.data_for(source,bank,probes,'train');assert family not in train['families']
        source_members=e.io.read(e.ROOT/entries[0]['source_membership'])
        assert source_members==dict(tasks=train['tasks'],groups=train['groups'],families=train['families'])
        kernel_path=e.ROOT/entries[0]['kernel_path'];assert e.io.sha(kernel_path.read_bytes())==entries[0]['kernel_sha256']
        kernels=e.io.read(kernel_path)
        tpred=dict(text=learn.predict_grid(kernels['text'],vectorize(train['texts'])),shared01=learn.predict_grid(kernels['shared01'],train['features']))
        expected_mean=train['quality'].mean(axis=0)
        for kind in ('text','shared01'):
            x=vectorize(train['texts']) if kind=='text' else train['features']
            w=np.ones(len(train['texts'])) if kind=='text' else np.tile([.5,1/6,1/6,1/6],len(train['texts']))
            pp=learn.fit_preprocessor(x,list(range(x.shape[1])),w)
            assert pp==kernels[kind]['preprocessor']
            unique=np.unique(learn.transform_features(pp,x),axis=0)
            for fitted in kernels[kind]['models'].values():
                np.testing.assert_allclose(fitted['offset'],expected_mean,atol=1e-10)
                # Every stored kernel landmark must be an exact source feature,
                # rather than an unnoticed target-family example.
                np.testing.assert_allclose(fitted['train_features'],(unique-np.asarray(fitted['center']))/np.asarray(fitted['scale']),atol=1e-10)
        target_cache={}
        for entry in entries:
            assert entry['family'] not in entry['source_families']
            for field in ('model','selection'):assert e.io.sha((e.ROOT/entry[field+'_path']).read_bytes())==entry[field+'_sha256']
            case=e.io.read(e.ROOT/entry['model_path']);selection=e.io.read(e.ROOT/entry['selection_path']);assert selection['labels_used'] is False
            assert case['source_families']==sorted(set(train['families']))
            assert case['actions']==[train['actions'][i] for i in case['indices']]
            np.testing.assert_allclose(case['train_mean_quality'],expected_mean[case['indices']],atol=1e-12)
            assert case['preference']==learn.preference(train['quality'][:,case['indices']],case['actions'])
            # Recompute every TRAIN-derived fixed/modal policy, not just its score.
            rebuilt=e.fitted_specs(dict(case),train,{k:dict(train_predictions=v) for k,v in tpred.items()},scenario,e.io.read(e.CODE/'comparison_strategies_v2.json'))
            assert rebuilt['specs']==case['specs'] and rebuilt['source_token_scale']==case['source_token_scale']
            if entry['benchmark'] not in target_cache:
                p=next(p for p in ps if p['scope']==scenario and p['manifest']['benchmark']==entry['benchmark'])
                target=e.data_for([p],bank,probes,'validation')
                assert not set(target['groups'])&set(train['groups'])
                pred=dict(text=learn.predict_grid(kernels['text'],vectorize(target['texts'])),shared01=learn.predict_grid(kernels['shared01'],target['features']))
                target_cache[entry['benchmark']]=target,pred
            target,pred=target_cache[entry['benchmark']]
            assert target['tasks']==selection['tasks'] and target['groups']==selection['groups']
            replay=e.freeze_decisions(case,target,pred);assert replay==selection['decisions']
            r,c,a,pair=e.score(case,target,replay,selection['identity'],strata)
            for d in replay:
                if d['status']!='available':continue
                manual_q=[];manual_t=[]
                for i in range(len(target['tasks'])):
                    if d.get('external_action'):
                        j=target['actions'].index(d['external_action'])
                        q=float(target['quality'][i,j]);t=float(target['tokens'][i,j])
                    elif d.get('weights') is not None:
                        q=sum(float(target['quality'][i,j])*weight for j,weight in zip(case['indices'],d['weights']))
                        t=sum(float(target['tokens'][i,j])*weight for j,weight in zip(case['indices'],d['weights']))
                    else:
                        offsets=range(3*i,3*i+3) if d['policy']=='shared_k1' else [i]
                        js=[case['indices'][d['choices'][offset]] for offset in offsets]
                        q=sum(float(target['quality'][i,j]) for j in js)/len(js)
                        t=sum(float(target['tokens'][i,j]) for j in js)/len(js)
                        if d['policy']=='shared_k1':t+=sum(float(v) for v in target['probe_tokens'][i])/3
                    manual_q.append(q);manual_t.append(t)
                np.testing.assert_allclose(pair['vectors'][d['id']]['quality'],manual_q,atol=1e-12)
                np.testing.assert_allclose(pair['vectors'][d['id']]['tokens'],manual_t,atol=1e-8,equal_nan=True)
            allrows+=r;allcontrasts+=c;av+=a
            decisions+=sum(len(d.get('choices',[])) for d in replay);refs+=1
        membership.append(dict(scenario=scenario,heldout_family=family,source_families=sorted(set(train['families'])),
            source_tasks=len(train['tasks']),source_groups=len(set(train['groups'])),inner_folds=len(learn.family_folds(train['families'])),target_families_excluded=True))
    assert e.serial(allrows)==e.io.read(e.DEST/'performance.json')['rows']
    assert e.serial(allcontrasts)==e.io.read(e.DEST/'contrasts.json')
    assert e.serial(av)==e.io.read(e.DEST/'availability.json')
    roster={r['id'] for r in e.io.read(e.CODE/'comparison_strategies_v2.json')['strategies']}
    for entry in manifest:
        available={r['policy'].split('::')[0] for r in av if all(r[k]==entry[k] for k in ('scenario','family','benchmark','condition','model_stratum'))}
        assert roster<=available
    audit=dict(status='passed',outer_folds=len(grouped),benchmark_cases=refs,deterministic_choices_replayed=decisions,
        source_fixed_and_modal_recomputed=True,target_family_excluded_from_fit_and_cv=True,all_roster_rows_present=True,
        metrics_and_token_proxy_recomputed=True,locked_test_used=False,folds=membership)
    e.save(e.DEST/'validation_manifest.json',audit)
    # Preserve historical effective runtime values, never relabel an old run with defaults.
    runtime=defaultdict(int)
    for p in ps:
        for row in p['rows']:
            config={k:v for k,v in row.get('effective_config',{}).items() if any(term in k.lower() for term in ('temperature','thinking','max_tokens','max_completion','seed','reasoning','model')) and not any(term in k.lower() for term in ('key','tokenizer','access'))}
            runtime[json.dumps(dict(benchmark=row['benchmark'],model=row['model'],harness=row['harness'],budget=row['budget'],config=config),sort_keys=True)]+=1
    e.save(e.DEST/'historical_runtime_audit.json',[dict(json.loads(k),portfolio_row_references=v) for k,v in runtime.items()])
    return allrows,allcontrasts,audit


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(str(v).replace('|',' / ') for v in r)+' |' for r in rows])


def macro(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['subgroup']=='all':groups[r['scenario'],r['condition'],r['model_stratum'],r['policy']].append(r)
    return [dict(scenario=s,condition=c,model_stratum=m,policy=p,benchmarks=len(rs),performance=float(np.mean([r['performance'] for r in rs])),
        mean_tokens=float(np.mean([r['mean_tokens'] for r in rs])) if all(r['mean_tokens'] is not None for r in rs) else None,
        families=len({r['family'] for r in rs})) for (s,c,m,p),rs in sorted(groups.items())]


def figures(rows):
    files=[]
    sets=sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows})
    for scenario,condition,model in sets:
        rs=[r for r in rows if (r['scenario'],r['condition'],r['model_stratum'],r['subgroup'])==(scenario,condition,model,'all')]
        benches=sorted({r['benchmark'] for r in rs});policies=sorted({r['policy'] for r in rs})
        palette=[plt.get_cmap('tab20')(i) for i in range(20)]+[plt.get_cmap('tab20b')(i) for i in range(20)]+[plt.get_cmap('tab20c')(i) for i in range(20)]
        fig,ax=plt.subplots(figsize=(max(13,len(benches)*1.4),8))
        for i,policy in enumerate(policies):
            selected=[r for r in rs if r['policy']==policy]
            ax.scatter([benches.index(r['benchmark'])+(i-(len(policies)-1)/2)*(.65/max(len(policies),1)) for r in selected],
                [r['performance'] for r in selected],s=37,edgecolors=[palette[i]],facecolors=[palette[i]] if policy in e.POLICIES else 'none',label=policy)
        ax.set(xticks=range(len(benches)),xticklabels=benches,ylabel='Native performance (%)',ylim=(-3,103),title=f'E08 family holdout: {scenario} / {model} / {condition}')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
        ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=6);fig.tight_layout()
        name='accuracy_'+e.io.key(scenario+condition+model)
        for ext in ('svg','png'):fig.savefig(REPORT/f'{name}.{ext}',dpi=150,bbox_inches='tight')
        plt.close(fig);files.append(dict(scenario=scenario,condition=condition,model_stratum=model,figure=name+'.svg'))
    for path in REPORT.glob('*.svg'):path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    return files


def main():
    rows,contrasts,validation=audit();cfg=e.io.read(e.DEST/'protocol.json');summary=e.io.read(e.DEST/'summary.json')
    macros=macro(rows);e.save(e.DEST/'macro.json',macros)
    counts=[]
    for scenario,condition,model in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows}):
        for policy in e.POLICIES:
            for baseline in ('uniform_random','best_fixed','train_modal_'+policy):
                rs=[r for r in contrasts if (r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'],r['metric'],r['subgroup'])==(scenario,condition,model,policy,baseline,'performance_pp','all')]
                counts.append(dict(scenario=scenario,condition=condition,model_stratum=model,policy=policy,baseline=baseline,benchmarks=len(rs),
                    above=sum(r['mean']>1e-10 for r in rs),below=sum(r['mean']< -1e-10 for r in rs),equal=sum(abs(r['mean'])<=1e-10 for r in rs),positive_ci=sum(r['ci_low']>1e-10 for r in rs)))
    e.save(e.DEST/'decision_counts.json',counts)
    takeaways=[]
    for scenario,model in [('qwen_main','Qwen'),('cross_model_shared_skills','all_models')]:
        def value(policy,condition='without_h3'):
            return next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(scenario,condition,model,policy))
        for policy in ('shared_k0','shared_k1'):
            count=next(r for r in counts if (r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'])==(scenario,'without_h3',model,policy,'uniform_random'))
            takeaways.append(f"- **{scenario} / {policy}, no H3**: macro average {value(policy):.2f}%, {value(policy)-value('uniform_random'):+.2f} pp vs Random and {value(policy)-value('best_fixed'):+.2f} pp vs source strong fixed; {count['above']}/{count['benchmarks']} benchmarks above Random, {count['positive_ci']} with fully positive paired CI. Macro-average difference vs its own source TRAIN-modal: {value(policy)-value('train_modal_'+policy):+.2f} pp.")
        takeaways.append(f"- {scenario}: k1−k0 macro-average quality difference {value('shared_k1')-value('shared_k0'):+.2f} pp. Adding H3 changes k0/k1 by {value('shared_k0','with_h3')-value('shared_k0'):+.2f}/{value('shared_k1','with_h3')-value('shared_k1'):+.2f} pp, respectively; this includes candidate expansion and refitting and is not a pure causal effect of H3.")
    e.save(e.DEST/'written_decision.json',dict(scope='exploratory offline transfer, not final model selection',findings=takeaways,
        next='Prioritize Qwen no-H3 task-only native transfer verification; diagnose/calibrate multi-model transfer before universal claims. Target-domain calibration would be adaptation, not zero-shot. Keep final TEST locked.',
        independent_api_probe_models='not yet available',live_transfer='not performed in E08 v1'))
    REPORT.mkdir(parents=True,exist_ok=True);plots=figures(rows);e.save(e.DEST/'figure_index.json',plots)
    coretable=table(['Scope','H3 condition','Executor/action models','Benchmarks','Shared k0','Shared k1','Random','Source TRAIN-best fixed'],[
        [s,c,m,next(r['benchmarks'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'])==(s,c,m))]+[
            f"{next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(s,c,m,p)):.2f}%" for p in ('shared_k0','shared_k1','uniform_random','best_fixed')]
        for s,c,m in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in macros})])
    texttable=table(['Scope','Condition','Models','Generic','Additive','Joint','Joint matched'],[
        [s,c,m]+[f"{next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(s,c,m,p)):.2f}%" for p in ('generic_task_only','additive','joint','joint_df_matched')]
        for s,c,m in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in macros})])
    primary=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3' and r['subgroup']=='all' and r['policy'] in CORE]
    pertask=table(['Benchmark','Policy','Performance','Mean observed tokens','Token coverage'],[
        [r['benchmark'],r['policy'],f"{r['performance']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",f"{r['known_token_tasks']}/{r['tasks']}"] for r in primary])
    counters=table(['Scope','Condition','Models','Router','Reference','Above / equal / below','Positive CI'],[
        [r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'],f"{r['above']} / {r['equal']} / {r['below']}",r['positive_ci']]
        for r in counts if r['policy'] in ('shared_k0','shared_k1') and r['baseline'] in ('uniform_random','best_fixed')])
    qat=table(['Benchmark','Subgroup','Condition','Policy','Performance'],[[r['benchmark'],r['subgroup'],r['condition'],r['policy'],f"{r['performance']:.2f}%"] for r in rows if r['scenario']=='qwen_main' and r['benchmark']=='LiveMath' and r['policy'] in CORE])
    failures=table(['Scope','Models','Benchmark','Router','Δ vs Random pp [95% CI]'],[
        [r['scenario'],r['model_stratum'],r['benchmark'],r['policy'],f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"]
        for r in contrasts if r['condition']=='without_h3' and r['subgroup']=='all' and r['metric']=='performance_pp' and r['policy'] in ('shared_k0','shared_k1') and r['baseline']=='uniform_random' and r['mean']<=1e-10])
    modal=table(['Scope','Models','Benchmark','Router','Δ vs own TRAIN-modal pp [95% CI]'],[
        [r['scenario'],r['model_stratum'],r['benchmark'],r['policy'],f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"]
        for r in contrasts if r['condition']=='without_h3' and r['subgroup']=='all' and r['metric']=='performance_pp' and r['policy'] in ('shared_k0','shared_k1','additive','joint') and r['baseline']=='train_modal_'+r['policy'] and r['scenario'] in ('qwen_main','cross_model_shared_skills') and (r['scenario']=='qwen_main' or r['model_stratum']=='all_models')])
    figs='\n\n'.join(f"### {p['scenario']} / {p['model_stratum']} / {p['condition']}\n\n![performance]({p['figure']})" for p in plots)
    unavailable=Counter((r['policy'].split('::')[0],r['reason']) for r in e.io.read(e.DEST/'availability.json') if r['status']!='available')
    avt=table(['Policy','Unavailable rows','Reason'],[[p,n,reason] for (p,reason),n in sorted(unavailable.items())])
    runtime=dict(scope='Offline E08 historical transfer; no new Qwen/vLLM run',target_calls=0,optimizer_calls=0,gpu_count=0,
        router_seed=42,split_seed=42,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,
        current_defaults_reference_only=cfg['default_qwen'],historical_effective_values='resuslts/E08/historical_runtime_audit.json; preserve unknown values',
        target_model_ids='Historical Qwen/Qwen3.5-9B plus per-record GPT-5.6, Sonnet 4.6, Sonnet 5 identifiers',
        qwen_thinking='Per historical captured emitted/runtime flag only; never inferred from visible text or reasoning_effort',
        qwen_reasoning_effort='Ignored by Qwen backend; historical captures may be incomplete',
        vllm_version='No new service used; historical value not reconstructed here',serve_command='No new service; historical record if captured only',
        model_revision='Historical per-record/source metadata; not asserted from the current service',
        optimizer_temperature='not invoked',target_temperature='historical, see audit',max_tokens='historical, see audit',
        tensor_parallel_size='unknown/not captured in this derivative',dtype='unknown/not captured in this derivative',
        max_model_length='unknown/not captured in this derivative',gpu_memory_setting='unknown/not captured in this derivative',
        tool_parser='benchmark-specific historical contract',auto_tool_choice='unknown/not captured in this derivative',
        chat_template_override='unknown/not captured in this derivative',base_url='No endpoint called',dollars=None,latency=None,dedicated_gpu_seconds=None)
    e.save(REPORT/'qwen_runtime_config.json',runtime);e.save(e.DEST/'qwen_runtime_config.json',runtime)
    text=f'''# E08: offline development validation across task families and model strata

This round completed **{summary['outer_folds']} outer held-out folds and {summary['benchmark_cases']} benchmark × candidate condition × model stratum results**. Qwen's nine benchmarks, the five shared by all four models, and Qwen's three-benchmark budget set are all covered; no-H3 is primary and with-H3 is a separate sensitivity analysis. No new LLM calls were made, no GPUs were used, and the final router TEST stays locked.

## Main results: beating Random and source strong fixed

{chr(10).join(takeaways)}

{coretable}

All numbers are benchmark-equal-weighted averages of native performance; task semantics differ, so graded scores are not binarized into a unified accuracy. The two Hotpot views each carry one benchmark weight but are isolated together in training/inner/outer splits. The Qwen five-benchmark model stratum and the Qwen nine-benchmark set use different source pools, so differences should not be attributed directly to the model.

{texttable}

In this round, **strong fixed is the configuration selected on source-family TRAIN**, not the target-family TRAIN optimum; the latter requires target-domain adaptation and is outside the zero-target-family-label protocol. Shared01 refits the joint k0/k1 predictor on all source families, which differs from the E07 in-domain model in training scope, k weights and number of cross-model candidates. Therefore the E07→E08 difference cannot be explained purely as generalization loss.

## Development threshold and failure scope

{counters}

By the user's criterion, a point estimate above Random meets the development threshold, and falling below strong fixed is allowed; the CI indicates evidence strength. All models and folds are kept; one cannot look at the full outer results, pick the best router, and call that same result a final confirmation. Below are the sets where Shared does not beat Random without H3:

{failures}

Failures may relate to the source task distribution, native harness/skill semantic differences, sample size, or missing/differently formatted probe features. These are explanations to be tested, not isolated causal root causes. Failure does not mean all routers are ineffective, and only positive sets must not be summarized.

## Per-task adaptation controls

{modal}

Each router's own TRAIN-modal is the modal prediction on this fold's source TRAIN, executed as fixed and paying no probe; the mode of predictions on target-domain text is not used. If there is still no gain over modal, beating Random can be explained by a fixed action preference. Action frequencies and fallback counts are in performance.json, with frequencies labeled as whole-benchmark scope; LiveMath subgroups do not pass off whole-benchmark counts as subgroup counts.

## Quality and resources for Qwen nine benchmarks without H3

{pertask}

Tokens are the historically returned input + output subtotal; Shared k1 includes one actually recorded Qwen H1 probe plus the three-repeat mean restart cost of the chosen configuration. Each probe yields one decision, then decisions are averaged within the task; the three probes are not merged into one free full-trajectory signal. Random is the uniform analytic expectation over the same candidate set, **not a new actual random execution in this round, nor a cost-matched mixture**.

Tasks without complete tokens stay NA, with no zero-filling, and there is no dollar, wall-time or exclusive-GPU cost. Source-token-normalized utility is saved in contrasts.json for all pre-declared lambda=0/.01/.03/.1/.3/1, valid only for comparisons with complete required costs; the scale is set from source TRAIN only. It is a resource-proxy sensitivity, not a cost-optimized router or an equal-cost deployment gain. Real execution gains still require a later E07-style native re-run.

## LiveMath subgroups

{qat}

meta/non_meta are only grouped reports under the same frozen fit, with the whole LiveMath family held out together; one group is not used for training while the other poses as an unseen family.

## Full comparison figures

Filled markers are learned routers, hollow markers are fixed/random controls; every available policy is kept in the corresponding benchmark figure. Missing budget/H3 entries are listed separately in availability and not filled with zero. Each figure corresponds to one candidate set and model stratum, without mixing inconsistent action spaces.

{figs}

## Protocol, configuration and leakage audit

1. In the outer loop, the entire target family is excluded from TRAIN, feature preprocessing, means/preferences, thresholds and hyperparameter selection. Hotpot Context/FullWiki share a family; all LiveMath months and meta/non_meta are held out together. Task-related canonical groups are preserved.
2. The inner loop does leave-one-source-family-out on source TRAIN. Each fold refits weighted-median imputation, the missing mask, centering/scaling and the RBF bandwidth; kernel regularization grid={cfg['kernel_lambdas']}, CV objective is mean source-task quality, with ties broken toward stronger regularization. The length threshold is selected only in the source inner loop.
3. Additive/Joint ridge lambda 10; Joint capacity matching uses effective degrees of freedom from the source feature design, not target labels. Text has 69 dimensions; Shared01 uses the existing 135-dimensional legal aggregate features, with k0 weight 1/2 and each of the three k1 at 1/6. This differs from the E06 all-k weights and is explicitly a new source-domain fitting protocol.
4. Strong fixed, fixed resource controls and model hyperparameters are re-selected separately for each candidate condition and fixed executor model; the shared kernel design only reuses the algebra of independent per-action regressions, so other actions' quality does not enter the selection for a given fixed executor model. Exactly duplicated feature rows are merged with equivalent weights; no tasks are subsampled away.
5. All source fits and target actions are saved and SHA-frozen first, and only then is target DEV quality evaluated together. Native quality follows the frozen audit; target correctness, task ID and repeat ID do not enter prediction features. The final router TEST was not parsed.
6. 95% paired CIs use a target-task canonical group bootstrap with 2000 resamples, seed42; repeated trajectories are first averaged within each task. CIs are conditional on historical data/frozen fits and do not cover retraining, outer-loop multiple comparisons or model version drift. Macro averages are descriptive summaries only, and the number of correlated folds is not used as an independent sample size.

Code tests check family isolation, equivalence of duplicate-row merging, non-interference of independent action labels, legal fallback, and Default/Medium isolation. An independent audit replays {validation['deterministic_choices_replayed']} deterministic actions and recomputes all source fixed/modal, quality and token-proxy metrics; see validation_manifest.json.

## Action binding and multi-model boundaries

What transfers here are semantic recipes such as NoSkill/SkillOpt/Trace2Skill; each target benchmark binds its own frozen skill files and native harness, and source-benchmark skill text is not executed on the target. Target skills may already have been trained/selected in the target domain, so the conclusion is only a **router-family holdout**, not zero-shot generalization of the whole system/skill; base-LLM pretraining contamination is unknown.

All cross-model actions and fixed executor models are two different analyses. A fixed executor model only selects among that model's configurations, and the diagnoser for all k1 is still Qwen. Legal probes with Sonnet/GPT as independent diagnosers are not yet integrated and are marked unavailable this round; these models' diagnostic ability is not inferred from Qwen trajectories. Historical API interface/thinking-mode differences are kept in the runtime audit, and interface advantages cannot be attributed entirely to the model itself.

Without H3: 7 restart actions for Qwen, 28 jointly for the four models; with H3: 9/36. Each model's NoSkill H1 Default is excluded from the restart space so that fixed executor models share the same recipe space and Qwen probes are not reused as final results; simple fixed is still an extra direct control. This joint space differs from the 31 no-H3 actions of E06 and has been refit. Budget has a separate 24 actions, not mixed into Default.

Unrecognized actions use the pre-declared fallback: source strong fixed first (when legal), otherwise the lexicographically first legal action; execution is refused if no legal binding exists. All current offline candidates have mappings in the target audit manifest, and whether fallback fired is reported from saved records. A missing fixed recipe is not renamed via fallback to pose as the original baseline.

## Required policy availability

{avt}

availability.json keeps all 14 items plus additional controls per fold. Reasons for High/Low/H3 being unavailable in a given scope are explicit; the max-train-token fixed policy is selected only when complete source costs exist, and an available subset is not passed off as the maximum over all candidates.

## Qwen Runtime Configuration

{table(['Field','Value'],[[k,str(v)] for k,v in runtime.items()])}

This round's configuration is saved in protocol.json/default_config_snapshots.json. The current checked-in configuration is used only as reproduction context; **historical records were not overwritten with the current temperature 0/thinking=false**. Historical effective_config per benchmark/model/harness/budget is summarized in historical_runtime_audit.json, and unknowns stay unknown. Optimizer, epoch, batch, reflection, edit, gate, slow-update/meta-skill and new skill checkpoint selection are not invoked this round (N/A); the router has only the source-TRAIN fitting described in this report. Frozen inputs, source model IDs and skill SHAs are in the original E03 audit and each target action contract. Full fits, private task manifests and prediction files are not uploaded. The saved total wall time for training/selection/scoring this round is {summary['elapsed_seconds']:.1f} s (including IO and statistics) and cannot be converted into target inference or GPU cost.

## Scope of applicability and specific failures

This round recommends continuing with **Qwen, no H3, task-only** as the main development line, but it cannot be written as generally beating strong fixed: Shared k0 beats Random on all nine benchmarks with four fully positive CIs, yet its macro average is still 0.43 pp below source strong fixed. The +1.28 pp macro average over its own TRAIN-modal comes mainly from LiveMath (+11.54 pp there, CI includes zero); evidence for per-task adaptation therefore remains limited.

The four-model joint action space does not currently support a general cross-family gain. With BigCode held out, Shared k0/k1 and source strong fixed all choose GPT-5.6 / H1 / Trace2Skill with target quality 0, while Random is 7.59%; this shows source fixed-configuration preferences can also fail, so it cannot be attributed entirely to the router. With LiveMath held out, Shared k0 mainly chooses Qwen recipes with quality 30.77%, below source strong fixed at 60.26%; with SQuAD held out, Shared k0/k1 are 62.82%/68.59%, below Random at 80.20%. These record the correspondence between current action choices and target results; they are not identified underlying model or interface faults.

Results for fixed executor models differ from joint-model routing: e.g., without H3, GPT-5.6 k0 has a macro average of 52.62%, above that model's Random at 51.59%, whereas Sonnet 4.6's Shared does not beat its Random macro average. A positive signal within one fixed model cannot be read as any cross-model switching being effective. The with-H3 sensitivity must also be kept; H3 cannot be inferred to be generally ineffective from the Qwen main-line choice.

## Next-step decisions

E08 offline development validation is complete; it delimits the model/family scope worth further study and does not prove a cross-family live equal-cost advantage. Follow-up candidates are decided by each fold's Random threshold and own-modal comparison, without letting the macro average mask failures. If the method needs changes, continue on development data and state their exploratory nature; final confirmation is reserved for E13, and the method must not be changed while looking at the final test.

Next, prioritize verifying cross-family native execution for Qwen no-H3 task-only, and fix the scope of applicability and the E13 confirmation protocol; four-model joint routing should first undergo source calibration/failure diagnosis, without directly claiming universal zero-shot results. If a small amount of target-domain TRAIN calibration is introduced, it should be stored as a separate development protocol and called domain adaptation, not zero-target-family-label. E09 with RL or additional probes is not entered automatically for now. Re-validation with other models as diagnosers and full dollar costs remain incomplete; the final TEST stays locked.

## Artifacts and reproduction

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e08
```

- code: paper_router/code/e08.py, e08_learning.py, transfer_router.py, report_e08.py, test_e08.py.
- public results: paper_router/resuslts/E08/; full metrics in performance.json, contrasts.json, macro.json, availability.json, plus audits.
- report: paper_router/report/E08/analysis.md and all SVG/PNG figures.
- private: resuslts/E08/private/ stores source fits, task manifests, target actions and paired vectors; not uploaded. Existing E00-E07 are kept.
'''
    (REPORT/'analysis.md').write_text(text)
    notes=e.ROOT/'paper_router/report/dated'/cfg['date'];notes.mkdir(parents=True,exist_ok=True)
    note=text
    for p in plots:
        note=note.replace('('+p['figure']+')','(e08_'+p['figure']+')')
        for ext in ('svg','png'):
            source=REPORT/Path(p['figure']).with_suffix('.'+ext);shutil.copyfile(source,notes/('e08_'+source.name))
    (notes/'paper_router_e08_transfer_analysis.md').write_text(note)
    e.save(notes/'e08_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(validation=validation,macro=[r for r in macros if r['policy'] in ('shared_k0','shared_k1','uniform_random','best_fixed')]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
