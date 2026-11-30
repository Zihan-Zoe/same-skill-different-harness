"""Accuracy-first tables and points for both frozen H3 candidate conditions."""
import csv
import json
from pathlib import Path
from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.pipeline import read,write,sha
from paper_router.code.report_e03 import table,fmt
from paper_router.code.report_e06 import E06Canvas

SOURCE=RESULTS_DIR/'E06/h3_accuracy_v1';REPORT=REPORT_DIR/'E06/h3_accuracy_v1'

def rows(name):
    with (SOURCE/name).open() as f:return list(csv.DictReader(f))

def run():
    REPORT.mkdir(parents=True,exist_ok=True)
    accuracy=rows('accuracy.csv');contrasts=rows('contrasts.csv');counts=rows('decision_counts.csv')
    lookup={(r['condition'],r['portfolio'],r['subgroup'],r['policy'],r['model'],r['k']):r for r in accuracy}
    delta={(r['condition'],r['portfolio'],r['subgroup'],r['policy'],r['model'],r['k'],r['baseline']):r for r in contrasts}
    cases=sorted({(r['condition'],r['scope'],r['portfolio'],r['benchmark']) for r in accuracy})
    main=[]
    for condition,scope,p,b in cases:
        for subgroup in (('all','meta','non_meta') if b=='LiveMath' else ('all',)):
            def get(policy,k=''):return lookup[condition,p,subgroup,policy,'',str(k)]
            d=delta[condition,p,subgroup,'evidence_shared','','1','uniform_random']
            fixed=delta[condition,p,subgroup,'evidence_shared','','1','best_fixed']
            main.append(dict(condition=condition,scope=scope,portfolio=p,benchmark=b,subgroup=subgroup,
                random_accuracy=float(get('uniform_random')['quality']),fixed_accuracy=float(get('best_fixed')['quality']),
                **{'router_k'+str(k):float(get('evidence_shared',k)['quality']) for k in range(4)},
                delta_random_pp=float(d['delta_pp']),ci_random_low_pp=float(d['ci_low_pp']),ci_random_high_pp=float(d['ci_high_pp']),
                delta_fixed_pp=float(fixed['delta_pp']),ci_fixed_low_pp=float(fixed['ci_low_pp']),ci_fixed_high_pp=float(fixed['ci_high_pp']),
                above_random=float(d['delta_pp'])>1e-10,random_evidence=d['evidence'],
                validation_tasks=int(d['validation_tasks']),validation_groups=int(d['validation_groups']),
                actions=int(get('evidence_shared',1)['actions'])))
    from paper_router.code.e04 import csv_save
    csv_save(REPORT/'primary_accuracy.csv',main)
    figures=[]
    colors={'random_accuracy':'#999999','fixed_accuracy':'#2171B5','router_k1':'#D73027'}
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        for scope in ('qwen_main','cross_model_shared_skills','qwen_budget'):
            selected=[r for r in main if r['condition']==condition and r['scope']==scope and r['subgroup']=='all']
            if not selected:continue
            c=E06Canvas(1450,580);left,right,top,bottom=85,1405,100,420
            c.text(35,35,'Router vs uniform random and TRAIN-best fixed',size=23,bold=True)
            c.text(35,65,condition+' / '+scope+'; shared router k=1; native accuracy/performance',size=14)
            for tick in range(5):
                y=bottom-tick/4*(bottom-top);c.line(left,y,right,y);c.text(left-15,y+4,str(tick*25),anchor='end',size=12)
            for i,r in enumerate(selected):
                x=left+(i+.5)*(right-left)/len(selected)
                c.text(x,bottom+28,r['benchmark'],anchor='middle',size=11)
                for j,field in enumerate(colors):
                    y=bottom-r[field]*(bottom-top)
                    c.marker(x+(j-1)*12,y,field,color=colors[field],solid=field=='router_k1',radius=5)
            for j,(field,label) in enumerate([('random_accuracy','Uniform random'),('fixed_accuracy','TRAIN-best fixed'),('router_k1','Shared router k=1')]):
                x=110+j*440;c.marker(x,495,field,color=colors[field],solid=field=='router_k1');c.text(x+15,500,label,size=14)
            c.text(35,550,'All k and per-k refits are reported separately. No validation-best router/k is selected. H3 budget cells are unavailable.',size=12)
            stem=condition+'_'+scope;c.save(REPORT/stem);figures.append(stem)
    lines=['# E06: Main Accuracy Comparison, With and Without H3','',
        '**The main question is now whether the router beats uniform random over the same candidate set, not whether quality must rise as k increases. The router is allowed to fall below the strong TRAIN fixed policy; both gaps are reported.** Beating random shows it is better than picking configurations indiscriminately; it is not enough to prove it beats the strong fixed policy, that per-task adaptation works, or that it is effective at equal cost.','',
        'This run shows the shared router with k=1 as the single diagnostic condition, and also fully reports k=0/1/2/3, Generic, Additive, Joint, capacity matching, and all 14 policies. k=1 is a display convention, not a user-specified optimal k, and k was not chosen on this validation; the priority adjustment without H3 is still a development-stage choice, and the final test stays locked.','',
        '## Decision Criteria','',
        '- router accuracy > random: meets the user-requested development point-estimate threshold; falling below the strong fixed policy is still allowed to continue.\n- Paired 95% CI lower bound > 0: additionally flagged as clearer positive evidence; when the CI crosses zero, a point-estimate lead must not be written up as confirmed.\n- Without H3: refit all learners, reselect the strong fixed policy, and recompute uniform random.\n- With H3: keep the original results as a control; if it does not beat random, that action space may be set aside as the main direction for now.\n- Native metrics include fractional-score tasks; accuracy/performance in the tables is not binarized, and graders are unchanged.','',
        '## Shared k=1 Summary','',table(['Candidate condition','Comparison sets','Above random / equal / below','CI vs random all positive','Above strong fixed / equal / below'],[
            [condition,rand['n'],f"{rand['above']} / {rand['equal']} / {rand['below']}",rand['positive_ci'],f"{fixed['above']} / {fixed['equal']} / {fixed['below']}"]
            for condition in ('without_h3','with_h3','budget_h1_h2')
            for rand in [next(r for r in counts if r['condition']==condition and r['k']=='1' and r['baseline']=='uniform_random')]
            for fixed in [next(r for r in counts if r['condition']==condition and r['k']=='1' and r['baseline']=='best_fixed')]]),'',
        'The main-experiment and cross-model sets overlap in tasks, so these counts are not numbers of independent successful trials. The three Budget sets have only H1/H2 and cannot compare H3.','',
        'Without H3, 13/14 sets reach the point-estimate threshold at k=1; Qwen SimpleQA is the only set below random. With H3, 12/14 sets still beat random, so H3 cannot be said to make the router generally ineffective. Without-H3 can be preferred as the simpler development main scope while keeping the with-H3 control. Neither group has an advantage over the strong fixed policy with a fully positive 95% interval; this does not violate this run\'s beat-random development threshold.','']
    macro=[]
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        for scope in ('qwen_main','cross_model_shared_skills','qwen_budget'):
            selected=[r for r in main if r['condition']==condition and r['scope']==scope and r['subgroup']=='all']
            if selected:
                macro.append(dict(condition=condition,scope=scope,benchmarks=len(selected),
                    **{field:sum(r[field] for r in selected)/len(selected) for field in ('router_k1','random_accuracy','fixed_accuracy')}))
    csv_save(REPORT/'macro_accuracy.csv',macro)
    lines += ['## Benchmark-Equal Macro Average','',table(['Condition','Scope','Router k1 %','Random %','Strong fixed %'],[
        [r['condition'],r['scope'],fmt(r['router_k1'],percent=True),fmt(r['random_accuracy'],percent=True),fmt(r['fixed_accuracy'],percent=True)] for r in macro]),'',
        'Equal-weight average over benchmarks, not a unified accuracy over pooled tasks, and not merged across scopes; in the nine Qwen benchmarks each of the two Hotpot views counts as one. The macro average does not replace per-benchmark paired CIs.','']
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        lines += ['## '+condition,'',table(['Scope / Benchmark','Actions','Tasks / groups','Random %','Strong fixed %','Router k0 / k1 / k2 / k3 %','k1−Random pp [95% CI]','k1−strong fixed pp [95% CI]'],[
            [r['scope']+' / '+r['benchmark']+(' / '+r['subgroup'] if r['subgroup']!='all' else ''),r['actions'],str(r['validation_tasks'])+' / '+str(r['validation_groups']),
             fmt(r['random_accuracy'],percent=True),fmt(r['fixed_accuracy'],percent=True),
             ' / '.join(fmt(r['router_k'+str(k)],percent=True) for k in range(4)),
             f"{r['delta_random_pp']:+.2f} [{r['ci_random_low_pp']:.2f}, {r['ci_random_high_pp']:.2f}]",
             f"{r['delta_fixed_pp']:+.2f} [{r['ci_fixed_low_pp']:.2f}, {r['ci_fixed_high_pp']:.2f}]"] for r in main if r['condition']==condition]),'']
        for stem in figures:
            if stem.startswith(condition+'_'):lines += ['!['+stem+']('+stem+'.png)', '']
    lines += ['## Full Counts per k','',table(['Candidate condition','k','Baseline','Above / equal / below','CI all positive'],[
        [r['condition'],r['k'],r['baseline'],f"{r['above']} / {r['equal']} / {r['below']}",r['positive_ci']] for r in counts]),'',
        '## Configuration and Reproduction','',
        'Reuses the E06 frozen data and E01 canonical TRAIN/validation: 5-fold CV within TRAIN, seed 42, RBF λ={0.1,1,10,100}; 69-dim text, 135-dim evidence. In shared, each task has total weight 1 and each k weight 1/4. The six nested permutations are first averaged within task; 2000 grouped paired bootstrap resamples; no multiple-comparison correction. All models and selections were frozen before computing validation scores.','',
        'Removing H3 takes the main-experiment actions 9→7 and cross-model 39→31; budget stays at 24. Both groups follow the E06 convention of excluding the exact Qwen NoSkill H1 Default probe action, without restoring to 8/32 or treating Default as Medium. Within each candidate set, random weights actions equally at 1/A; the strong fixed policy is selected only by mean TRAIN quality. The candidate-set change from removing H3 also changes the difficulty of random, so "beats random" cannot be compared directly as absolute superiority between the two action spaces.','',
        'The 14 without-H3 sets were retrained; the original 14 with-H3 sets and 3 budget sets reuse verified E06 models. Only accuracy is compared here; target models were not rerun and no GPU was used. Historical model IDs, backend, temperature, thinking, budget, and skill sources follow the [E06 config](../resolved_analysis_config.json) and [Qwen runtime record](../qwen_runtime_config.json); unknown fields are not filled with current defaults. The new analysis config is in [resolved_config.json](resolved_config.json).','',
        '## How to Use the Conclusions','',
        'First use the without-H3 table to identify benchmarks and router conditions that beat random; point-estimate leads whose CI crosses zero stay pending verification. Falling below the strong fixed policy is no longer automatically a failure, but it limits any paper claim that the method beats strong baselines. Also check the action distribution, so that always choosing one good action is not interpreted as per-task routing ability.','',
        'Full H3 results are kept; whether to temporarily remove it from the main research scope belongs to the next-stage development protocol, and unfavorable results must not be deleted, nor the same validation re-labeled as an independent test after scope selection. The earlier E06 finding that "more probes give no stable gain" answers only the evidence-increment question and can hold simultaneously with this run\'s "router beats random".','',
        'All policies and the LiveMath stratification are in [accuracy.csv](accuracy.csv); per-router/k paired differences vs random and the strong fixed policy are in [contrasts.csv](contrasts.csv); availability of the 14 policies is in [availability.csv](availability.csv). Models and per-task data are kept locally only.','',
        'Run: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e06_h3_accuracy`; validate: `python -m paper_router.code.validate_e06_h3_accuracy` (run via uv); report: `uv run --no-sync python -m paper_router.code.report_e06_h3_accuracy`.','']
    for name in ('accuracy.csv','contrasts.csv','availability.csv','decision_counts.csv','resolved_config.json','summary.json','validation.json'):
        (REPORT/name).write_bytes((SOURCE/name).read_bytes())
    (REPORT/'analysis.md').write_text('\n'.join(lines).rstrip()+'\n')
    write(REPORT/'report_summary.json',dict(figures=figures,primary_rows=len(main),primary_k=1,all_k_reported=True))
    note=ROOT/'paper_router/report/dated/20260909/paper_router_e06_h3_accuracy.md'
    note.write_text('# E06 accuracy main comparison\n\n[Report, all configurations, and figures](../../../report/E06/h3_accuracy_v1/analysis.md).\n\nCompares the router with and without H3 against uniform random and the strong TRAIN fixed policy; without-H3 is retrained, and the router may fall below the strong fixed policy but its difference from random must be stated explicitly. No new GPU/API calls.\n\n![Qwen without H3](../../../report/E06/h3_accuracy_v1/without_h3_qwen_main.png)\n')
    print(json.dumps(read(REPORT/'report_summary.json')))

if __name__=='__main__':run()
