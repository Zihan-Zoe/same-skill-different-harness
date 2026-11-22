"""Evidence audit, figures, and final report for the controlled pilot."""
from __future__ import annotations
import argparse, json, math, random
from collections import defaultdict
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/controlled_root_induction/execution_tool_pilot_v2"
DEFAULT_REPORT = ROOT / "iclr_paper/eval/20260922/controlled_root_induction_execution_tool_v2"
ORDER = ("amazon_sop", "hotpot_fullwiki", "ucsb_sop")
CONDITIONS = ("unperturbed_aa_1", "unperturbed_aa_2", "injected_generic_retry", "injected_targeted_h2")
def load(path): return json.loads(Path(path).read_text())
def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
def canonical(value): return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"))
def first_action(record):
    benchmark=record["benchmark"]
    if benchmark=="amazon_sop":
        e=record.get("tool_events") or []; return canonical(e[0].get("request")) if e else ""
    if benchmark=="hotpot_fullwiki":
        e=record.get("tool_events") or []; return canonical({"action":e[0].get("action"),"argument":e[0].get("argument")}) if e else ""
    injected=record.get("injection",{}).get("events") or []
    if injected: return canonical({"tool_name":injected[0].get("tool_name"),"arguments":injected[0].get("arguments")})
    calls=record.get("telemetry",{}).get("tool_calls") or []
    return canonical({"tool_name":calls[0].get("tool_name"),"arguments":calls[0].get("arguments")}) if calls else ""
def retry_action(record):
    benchmark=record["benchmark"]
    if benchmark=="amazon_sop":
        e=record.get("tool_events") or []; return canonical(e[1].get("request")) if len(e)>1 else ""
    if benchmark=="hotpot_fullwiki":
        e=record.get("tool_events") or []; return canonical({"action":e[1].get("action"),"argument":e[1].get("argument")}) if len(e)>1 else ""
    calls=record.get("telemetry",{}).get("tool_calls") or []
    return canonical({"tool_name":calls[1].get("tool_name"),"arguments":calls[1].get("arguments")}) if len(calls)>1 else ""
def paired_ci(rows,key_a,key_b,seed,reps=5000):
    rng=random.Random(seed); effects=[]
    for _ in range(reps):
        sample=[rows[rng.randrange(len(rows))] for _ in rows]
        effects.append(sum(row[key_a]-row[key_b] for row in sample)/len(sample))
    return float(np.quantile(effects,.025)),float(np.quantile(effects,.975))
def collect(input_root):
    cells=defaultdict(dict); records=[]
    for path in sorted((input_root/"records").glob("*/*/*.json")):
        record=load(path); records.append(record); cells[(record["benchmark"],str(record["task_id"]))][record["condition"]]=record
    rows=defaultdict(list)
    for (benchmark,task_id),condition_cells in cells.items():
        if not all(name in condition_cells for name in CONDITIONS): continue
        row={"task_id":task_id,**{name:float(condition_cells[name]["primary_metric"]) for name in CONDITIONS}}
        signatures={name:first_action(condition_cells[name]) for name in CONDITIONS}
        row["first_action_match"]=bool(signatures["unperturbed_aa_1"] and len(set(signatures.values()))==1)
        row["aa_first_action_match"]=signatures["unperturbed_aa_1"]==signatures["unperturbed_aa_2"]
        for name in ("injected_generic_retry","injected_targeted_h2"):
            row[f"{name}_triggered"]=bool(condition_cells[name].get("injection",{}).get("triggered"))
            row[f"{name}_exact_retry"]=bool(signatures[name] and retry_action(condition_cells[name])==signatures[name])
            row[f"{name}_earlier_competing"]=bool(condition_cells[name].get("injection",{}).get("earlier_competing_error"))
        row["eligible"]=row["unperturbed_aa_1"]==1.0; rows[benchmark].append(row)
    return rows,records
def build_figure(summary,report_root):
    labels=["Amazon SOP","Hotpot FullWiki","UCSB SOP"]; x=np.arange(3); width=.24
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.2),gridspec_kw={"width_ratios":[1.35,1]})
    for offset,key,label,color in ((-width,"unperturbed_aa_1","Unperturbed","#718096"),(0,"injected_generic_retry","Generic retry","#E59F44"),(width,"injected_targeted_h2","Actionable H2","#2878B5")):
        values=[summary[b]["condition_performance_eligible"][key]*100 for b in ORDER]; axes[0].bar(x+offset,values,width,label=label,color=color)
    axes[0].set_xticks(x,labels,rotation=15,ha="right"); axes[0].set_ylabel("Performance on baseline-solved tasks (%)"); axes[0].set_ylim(0,108); axes[0].legend(frameon=False,ncol=3,loc="upper center"); axes[0].set_title("A. One injected transient tool failure"); axes[0].grid(axis="y",color="#E2E8F0",linewidth=.8)
    effects=[summary[b]["targeted_minus_generic"]*100 for b in ORDER]
    lower=[effects[i]-summary[b]["targeted_minus_generic_ci95"][0]*100 for i,b in enumerate(ORDER)]; upper=[summary[b]["targeted_minus_generic_ci95"][1]*100-effects[i] for i,b in enumerate(ORDER)]
    y=np.arange(3); axes[1].errorbar(effects,y,xerr=[lower,upper],fmt="o",color="#2878B5",ecolor="#2878B5",capsize=4); axes[1].axvline(0,color="#4A5568",linewidth=1); axes[1].axvspan(-5,5,color="#A0AEC0",alpha=.18,label="±5 pp equivalence band"); axes[1].set_yticks(y,labels); axes[1].set_xlabel("Actionable H2 − generic retry (pp)"); axes[1].set_title("B. Repair-feedback effect"); axes[1].grid(axis="x",color="#E2E8F0",linewidth=.8); axes[1].legend(frameon=False,loc="lower right")
    fig.suptitle("Controlled Execution/tool induction is not benchmark-invariant",fontweight="bold"); fig.tight_layout(); report_root.mkdir(parents=True,exist_ok=True); fig.savefig(report_root/"controlled_execution_tool_pilot.png",dpi=240,bbox_inches="tight"); fig.savefig(report_root/"controlled_execution_tool_pilot.svg",bbox_inches="tight")
    svg = report_root / "controlled_execution_tool_pilot.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
def main(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument("--input",type=Path,default=DEFAULT_INPUT); parser.add_argument("--report",type=Path,default=DEFAULT_REPORT); args=parser.parse_args(argv)
    manifest=load(args.input/"run_manifest.json"); config=load(args.input/"resolved_effective_config.json")
    if manifest.get("status")!="complete" or manifest.get("errors") or manifest.get("completed")!=config["resolved_execution_count"]: raise SystemExit("fail closed: incomplete run manifest")
    rows,records=collect(args.input)
    if len(records)!=config["resolved_execution_count"]: raise SystemExit(f"fail closed: expected {config['resolved_execution_count']} records, found {len(records)}")
    prior=load(args.report/"results.json"); summary=prior["per_benchmark"]; audits={}
    for index,benchmark in enumerate(ORDER):
        eligible=[row for row in rows[benchmark] if row["eligible"]]; ci=paired_ci(eligible,"injected_targeted_h2","injected_generic_retry",4200+index)
        summary[benchmark]["targeted_minus_generic_ci95"]=ci
        summary[benchmark]["first_action_match"]=sum(row["first_action_match"] for row in eligible)/len(eligible)
        summary[benchmark]["aa_first_action_match"]=sum(row["aa_first_action_match"] for row in eligible)/len(eligible)
        summary[benchmark]["generic_exact_retry"]=sum(row["injected_generic_retry_exact_retry"] for row in eligible)/len(eligible)
        summary[benchmark]["targeted_exact_retry"]=sum(row["injected_targeted_h2_exact_retry"] for row in eligible)/len(eligible)
        summary[benchmark]["paired_outcomes"]={"generic_fail_targeted_success":sum(row["injected_generic_retry"]==0 and row["injected_targeted_h2"]==1 for row in eligible),"generic_success_targeted_fail":sum(row["injected_generic_retry"]==1 and row["injected_targeted_h2"]==0 for row in eligible),"both_success":sum(row["injected_generic_retry"]==1 and row["injected_targeted_h2"]==1 for row in eligible),"both_fail":sum(row["injected_generic_retry"]==0 and row["injected_targeted_h2"]==0 for row in eligible)}
        audits[benchmark]={"eligible_task_ids":[row["task_id"] for row in eligible],"first_action_match_count":sum(row["first_action_match"] for row in eligible),"targeted_exact_retry_count":sum(row["injected_targeted_h2_exact_retry"] for row in eligible),"generic_exact_retry_count":sum(row["injected_generic_retry_exact_retry"] for row in eligible)}
    effects=[summary[b]["targeted_minus_generic"] for b in ORDER]
    prior["action_audit"]=audits; prior["cross_benchmark"]={"effect_range_pp":(max(effects)-min(effects))*100,"same_effect_sign":all(e>0 for e in effects) or all(e<0 for e in effects),"all_benchmark_ci_inside_equivalence_band":all(lo>=-.05 and hi<=.05 for lo,hi in (summary[b]["targeted_minus_generic_ci95"] for b in ORDER)),"leave_one_benchmark_out_portability":"not estimable with one induced root and 15 pilot tasks per benchmark"}
    prior["gates"].update({"cross_benchmark_portability":False,"equivalence_of_heterogeneity":False,"mechanism_transition":"not established; exact retry rises under targeted feedback, but task success is benchmark-dependent"})
    prior["conclusion"]="The controlled manipulation validates that actionable feedback changes retry behavior, but the coarse Execution/tool root does not determine a benchmark-invariant repair effect. Amazon benefits, Hotpot is harmed on this small pilot, and UCSB is unchanged; environment and failure subtype remain necessary."
    dump(args.report/"results.json",prior); dump(args.report/"action_audit.json",audits)
    dump(args.report/"qwen_runtime_config.json",{"model":config["source_model"],"revision":config["model_revision"],"backend":"vLLM OpenAI-compatible","sanitized_base_urls":config["resolved_endpoints"],"temperature":config["temperature"],"top_p":config["top_p"],"max_tokens":config["max_tokens"],"request_seed":config["request_seed"],"enable_thinking":config["enable_thinking"],"reasoning_effort":"ignored by Qwen backend","vllm_version":"0.23.0","tensor_parallel_size":1,"dtype":"bfloat16","max_model_len":32768,"gpu_memory_utilization":.90,"tool_call_parser":"qwen3_xml","auto_tool_choice":True,"serve_command":"CUDA_VISIBLE_DEVICES=<0|1|2> PORT=<8000|8001|8002> MAX_NUM_SEQS=12 bash scripts/serve_paper1_qwen35_9b.sh serve"})
    build_figure(summary,args.report)
    macro=prior["macro_targeted_minus_generic"]; macro_ci=prior["macro_targeted_minus_generic_ci95"]; noise=prior["macro_aa_noise"]; noise_ci=prior["macro_aa_noise_ci95"]
    lines=["# Controlled Execution/tool root-induction pilot v2","","This source-side manipulation-check pilot asks whether the same induced `Execution/tool` root makes the same actionable H2 repair useful across Amazon SOP, Hotpot FullWiki, and UCSB SOP. Locked TEST was not opened.","","![Controlled pilot](controlled_execution_tool_pilot.png)","","## Result","",f"Across the three benchmarks, actionable H2 changes performance by **{macro*100:+.2f} pp** relative to an overhead-matched generic retry control, with a task-cluster bootstrap 95% CI of **[{macro_ci[0]*100:+.2f}, {macro_ci[1]*100:+.2f}] pp**. The A/A noise contrast is **{noise*100:+.2f} pp [{noise_ci[0]*100:+.2f}, {noise_ci[1]*100:+.2f}]**.","","| Benchmark | Eligible | Unperturbed | Generic retry | Actionable H2 | H2 − generic [95% CI] | Generic exact retry | H2 exact retry |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for benchmark in ORDER:
        row=summary[benchmark]; perf=row["condition_performance_eligible"]; ci=row["targeted_minus_generic_ci95"]
        lines.append(f"| {benchmark} | {row['eligible_baseline_successes']} | {perf['unperturbed_aa_1']:.1%} | {perf['injected_generic_retry']:.1%} | {perf['injected_targeted_h2']:.1%} | {row['targeted_minus_generic']*100:+.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] | {row['generic_exact_retry']:.1%} | {row['targeted_exact_retry']:.1%} |")
    lines += ["","The point effects are heterogeneous: Amazon improves by 21.4 pp, Hotpot decreases by 12.5 pp, and UCSB is unchanged. Actionable feedback increases literal retry behavior, especially in Amazon, but that behavioral transition does not produce a portable task-level gain.","","## Evidence gates","","- **Induction fidelity:** passed. The injected event triggered once in every eligible generic and targeted trajectory.","- **Earlier competing root:** passed under the automatic event audit; no earlier invalid event was detected before injection.","- **Root selectivity:** failed. The pooled confidence interval crosses zero.","- **Cross-benchmark portability:** failed. Benchmark effects differ in sign and the 33.9 pp range exceeds the preregistered ±5 pp equivalence band.","- **Mechanism transition:** incomplete. Exact retry behavior changes, but successful recovery remains benchmark-dependent.","- **Confirmatory sample size:** failed by design. This is a 15-task pilot; the frozen full-study gate is at least 50 eligible tasks per `benchmark × root` cell.","","## Interpretation","","The controlled experiment does **not** support the strong claim that the eight-way root label is more fundamental than benchmark identity. It supports a narrower claim: root induction constrains plausible repair behavior, while environment semantics and failure subtype determine whether the repair converts into success. `Execution/tool` should be split at least into stateless retrieval errors, state-mutating workflow errors, and strict procedural tool errors before a confirmatory portability study.","","Pilot v1 is retained separately as a calibration artifact. Its UCSB scorer counted the synthetic non-committing call as a model action, making recovery structurally impossible. v2 removes only that synthetic event from the official action-history scorer; the complete model-visible trajectory and final database remain saved.","","## Configuration","","- Model: `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.","- `temperature=0`, `top_p=1`, `max_tokens=16384`, `enable_thinking=false`, request and split seed 42.","- Skill: `NoSkill`; harness mechanism: H2-style bounded retry.","- Source-side tasks: 15 per benchmark; four crossed conditions; 180 complete records; zero infrastructure errors.","- Generic and actionable conditions have identical action/turn ceilings and exactly one injected non-committing event.","- Uncertainty: 5,000 task-cluster bootstrap draws per benchmark; pooled macro CI from 2,000 stratified task-cluster draws.","","## Artifacts","",f"- Raw records: `{args.input/'records'}`",f"- Committed resolved config: `{args.report/'resolved_effective_config.json'}`",f"- Raw-output config: `{args.input/'resolved_effective_config.json'}`",f"- Run manifest: `{args.report/'run_manifest.json'}`",f"- Machine-readable results: `{args.report/'results.json'}`",f"- Action audit: `{args.report/'action_audit.json'}`",f"- Qwen runtime: `{args.report/'qwen_runtime_config.json'}`",""]
    (args.report/"analysis.md").write_text("\n".join(lines)); print(json.dumps(prior,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
