"""One isolated benchmark/harness/budget/arm/repeat cell on one endpoint."""
from __future__ import annotations
import argparse, copy, hashlib, importlib, inspect, json, os, sys, time, traceback, types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.paper1_budget_failures import FAILURE_POLICY_VERSION, error_kind, infrastructure
OUT=ROOT/'outputs/paper1_budget_sweep_20260908'
BUDGETS={'Low':dict(max_tokens=4096,max_turns=3,timeout_seconds=120),'Medium':dict(max_tokens=16384,max_turns=30,timeout_seconds=360),'High':dict(max_tokens=32768,max_turns=60,timeout_seconds=720)}
ARMS=('no_skill','direct_synthesis','skillopt','trace2skill')
MODULES={'simpleqa':'SimpleQA.paper1_final.paper1_simpleqa_final.protocol','squad':'SQuAD.paper1_final.paper1_squad_final.protocol','hotpot_context':'HotpotQA.paper1_final.paper1_hotpotqa_final.protocol','hotpot_fullwiki':'HotpotQA.paper1_final.paper1_hotpotqa_final.protocol','livemath':'LiveMathematicianBench.paper1_final.paper1_livemath_final.protocol'}
BASE=ROOT/'outputs/paper1_final'
ROOTS={'spreadsheet':BASE/'spreadsheetbench/qwen35_9b_seed42_eval42_repeat3_final_v3','ucsb':BASE/'ucsb_sop_bench/qwen35_9b_seed42_eval42_repeat3_full_v1','amazon':BASE/'amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1','bigcode':BASE/'bigcodebench_hard/qwen35_9b_seed42_eval42_v1'}
def read(p): return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(v,indent=2,default=str)+'\n');os.replace(temp,p)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cellpath(a):return OUT/a.phase/a.benchmark/a.harness/a.budget/f'repeat_{a.repeat}'/a.arm
def clone_h1(fn):
 ns=dict(fn.__globals__);source=inspect.getsource(fn).replace('"H2"','"H1"');exec(compile(source,inspect.getfile(fn),'exec'),ns);return ns[fn.__name__]
def setup(a):
 b=copy.deepcopy(BUDGETS[a.budget]);role='harness_val' if a.phase=='qualification' else 'test';ep=a.endpoint
 cfg={'budget':b,'target_model':'Qwen/Qwen3.5-9B','temperature':0.,'top_p':1.,'seed':42,'chat_template_kwargs':{'enable_thinking':False},'endpoint':ep,'harness':a.harness,'arm':a.arm,'repeat':a.repeat,'benchmark':a.benchmark,'role':role}
 if a.benchmark in MODULES or a.benchmark=='bigcode':
  if a.benchmark=='bigcode':
   p=types.ModuleType('paper1_budget_frozen_bigcode');p.__file__=str(ROOT/'BigCodeBench/paper1_final/paper1_bigcodebench_hard_final/protocol.py')
   source=OUT/'frozen_bigcode/protocol.py';exec(compile(source.read_text(),str(source),'exec'),p.__dict__)
   p.CONFIG=copy.deepcopy(read(ROOTS['bigcode']/'S0/freeze_manifest.json')['protocol']);p.EVAL_ENV=Path(p.CONFIG['evaluator_environment']);p.LOCAL_RUNNER=OUT/'frozen_bigcode/local_evaluator_runner.py'
   p.PRIVATE=read(p.SPLIT/role/'evaluator_private.json');cfg['historical_implementation_commit']='7dcc253';cfg['source_sha256']=digest(source)
   p.verify_official_evaluator()
  else:p=importlib.import_module(MODULES[a.benchmark]);cfg['source_sha256']=digest(p.__file__)
  cfg['base_config']=copy.deepcopy(p.CONFIG)
  if a.benchmark=='livemath':
   rows=read(p.SPLIT/('harness_val8' if role=='harness_val' else 'test')/'items.json');fn=lambda item,out:p.run_task(item=item,arm=a.arm,harness=a.harness,budget=b,base_url=ep,out=out)
  else:
   p.CONFIG['max_tokens']=b['max_tokens'];p.CONFIG['timeout_seconds']=b['timeout_seconds'];p.CONFIG['max_recovery_attempts']=min(3,b['max_turns']-1)
   if a.benchmark.startswith('hotpot_'):
    view=a.benchmark.removeprefix('hotpot_');p.CONFIG['max_tool_calls']=min(p.CONFIG['max_tool_calls'],b['max_turns']-1)
    # Keep native recovery; additionally enforce total target calls per task.
    import threading
    state=threading.local();original=p.call
    def bounded(*args,**kw):
     if state.calls>=b['max_turns']:raise RuntimeError('task budget exhausted: target turn cap')
     state.calls+=1;return original(*args,**kw)
    p.call=bounded
    rows=read(p.SPLIT/view/role/'items.json')
    def fn(item,out):state.calls=0;return p.run_task(item,a.arm,view,a.harness,ep,out)
   elif a.benchmark=='simpleqa':
    rows=read(p.SPLIT/role/'items.json');original_grade=p.grade
    def fixed_grader(client,item,answer):return original_grade(client.with_options(timeout=700),item,answer)
    p.grade=fixed_grader;cfg['grader']=dict(model=p.CONFIG['grader_model'],max_tokens=16,timeout_seconds=700,seed=42,temperature=0,enable_thinking=False)
    fn=lambda item,out:p.run_task(item,a.arm,a.harness,ep,ep,out)
   else:rows=read(p.SPLIT/role/'items.json');fn=lambda item,out:p.run_task(item,a.arm,a.harness,ep,out)
  paths=getattr(p,'ARM_PATHS',getattr(p,'SKILLS',{}));skill=paths.get(a.arm)
  cfg['skill_sha256']=digest(skill) if skill else hashlib.sha256(b'').hexdigest();cfg['effective_config']=p.CONFIG
 elif a.benchmark=='spreadsheet':
  from SpreadsheetBench.paper1_final.paper1_spreadsheet_final import s9 as p
  root=ROOTS['spreadsheet'];p.require_s0(root);s1=p.require_s1(root);p._install_budget(b);cfg['runtime']=p.clean.configure_external_target(ep)
  rows=read(p.VAL16) if role=='harness_val' else read(Path(p.require_s0(root)['locked_test']['path']))
  rec=s1['arms'][a.arm];package=Path(rec.get('package') or Path(rec['entrypoint']).parent);cfg['package']=rec;cfg['source_sha256']=digest(p.__file__)
  fn=lambda item,out:p.clean.run_task(item=item,harness=a.harness,package=package,out_dir=out)
 elif a.benchmark=='ucsb':
  from SOPBench.paper1_final.paper1_sop_s9 import pipeline as p
  rows=read(p.VAL_TASKS) if role=='harness_val' else read(read(ROOTS['ucsb']/'S0/freeze_manifest.json')['locked_test']['path'])
  handler=p.make_handler(ep.removesuffix('/v1'),b);skillpath=p.ARM_PATHS.get(a.arm);skill=skillpath.read_text() if skillpath else '';cfg['skill_sha256']=hashlib.sha256(skill.encode()).hexdigest();cfg['source_sha256']=digest(p.__file__)
  attempt=clone_h1(p.run_attempt) if a.harness=='H1' else p.run_attempt
  def fn(item,out):
   out.mkdir(parents=True,exist_ok=True);selected=attempt(item,handler,skill,b);result=dict(task_id=item['id'],harness=a.harness,arm=a.arm,selected=selected,hard=int(selected['evaluation']['success']),error='');write(out/'result.json',result);return result
 elif a.benchmark=='amazon':
  from AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 import s9 as p
  # Load the exact runner bytes recorded by S0, without changing the worktree.
  source=OUT/'frozen_amazon/protocol.py';frozen=read(ROOTS['amazon']/'S0/freeze_manifest.json')
  assert digest(source)==frozen['implementation']['runner_sha256']
  native=types.ModuleType('paper1_budget_frozen_amazon');sys.modules[native.__name__]=native
  native.__file__=p.base.__file__;exec(compile(source.read_text(),str(source),'exec'),native.__dict__)
  original_hashes=native._implementation_hashes
  def actual_loaded_hashes():
   hashes=original_hashes();hashes['runner_sha256']=digest(source);return hashes
  native._implementation_hashes=actual_loaded_hashes;p.base=native
  runtime=p._require_base_freezes(ROOTS['amazon'],require_s4=True);p.base.CONFIG['max_turns']=b['max_turns'];p.base.CONFIG['timeout_seconds']=b['timeout_seconds'];runtime=dict(runtime,max_tokens=b['max_tokens'],s9_max_turns=b['max_turns'],s9_timeout_seconds=b['timeout_seconds'])
  rows=read(p.base.SPLIT/role/'items.json');run=clone_h1(p._run_task_unlocked) if a.harness=='H1' else p._run_task_unlocked
  fn=lambda item,out:run(item,a.arm,ep,out,runtime,b);cfg['runtime']=runtime;cfg['base_config']=frozen['protocol'];cfg['effective_config']=p.base.CONFIG;cfg['source_sha256']=digest(p.__file__);cfg['frozen_runner_sha256']=digest(source)
 else:raise ValueError(a.benchmark)
 cfg['tasks_sha256']=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest();cfg['tasks']=len(rows)
 return rows,fn,cfg

def run_or_resume_task(item, dest, fn):
 """Reuse completed/terminal executions; archive only unresolved infrastructure."""
 tid=str(item.get('id') or item.get('task_id'));out=Path(dest)/'tasks'/tid.replace('/','__').replace(':','__');path=out/'result.json'
 if path.exists():
  previous=read(path)
  if error_kind(previous)!='infrastructure':return previous
  path.rename(path.with_name(f'result.infrastructure.{time.time_ns()}.json'))
 try:result=fn(item,out)
 except Exception as exc:
  result=dict(task_id=tid,hard=0,error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());write(path,result)
 return result

def failure_summary(results):
 counts=Counter(error_kind(result) for result in results)
 return dict(failure_policy_version=FAILURE_POLICY_VERSION,
             terminal_failure_counts={kind:counts[kind] for kind in ('context_limit_exceeded','task_failure')},
             context_limit_exceeded_count=counts['context_limit_exceeded'])

def main():
 q=argparse.ArgumentParser();q.add_argument('--benchmark',required=True);q.add_argument('--harness',choices=['H1','H2'],required=True);q.add_argument('--budget',choices=BUDGETS,required=True);q.add_argument('--arm',choices=ARMS,required=True);q.add_argument('--repeat',type=int,required=True);q.add_argument('--phase',choices=['qualification','test'],required=True);q.add_argument('--endpoint',required=True);q.add_argument('--workers',type=int,default=15);q.add_argument('--preflight-only',action='store_true');a=q.parse_args()
 rows,fn,cfg=setup(a);dest=cellpath(a);cfg['workers']=a.workers;cfg['command']=sys.argv
 cfg.update(failure_policy_version=FAILURE_POLICY_VERSION,runner_source_sha256=digest(__file__),failure_classifier_source_sha256=digest(ROOT/'scripts/paper1_budget_failures.py'))
 write(dest/'effective_config.json',cfg);print(json.dumps(cfg,indent=2,default=str),flush=True)
 if a.preflight_only:return
 if a.phase=='test':
  gate=OUT/'qualification'/a.benchmark/a.harness/a.budget/'repeat_1'/a.arm/'summary.json'
  assert read(gate)['status']=='complete',f'unqualified {gate}'
 start=time.time()
 results=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for future in as_completed([pool.submit(run_or_resume_task,item,dest,fn) for item in rows]):
   results.append(future.result())
   if len(results)%10==0:write(dest/'progress.json',dict(done=len(results),total=len(rows),elapsed=time.time()-start))
 errors=[r.get('error') for r in results if error_kind(r)=='infrastructure']
 summary=dict(status='blocked' if errors else 'complete',records=len(results),infra_errors=errors,elapsed_seconds=time.time()-start,config_sha256=digest(dest/'effective_config.json'),budget=BUDGETS[a.budget],harness=a.harness,arm=a.arm,repeat=a.repeat)
 summary.update(failure_summary(results))
 write(dest/'summary.json',summary);print(json.dumps(summary),flush=True)
 if errors:raise SystemExit(2)
if __name__=='__main__':main()
