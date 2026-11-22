"""API-only, one-repeat budget cell. No local inference server is started."""
from __future__ import annotations
import argparse,copy,hashlib,importlib,inspect,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BUDGETS={'Low':{'max_tokens':4096,'max_turns':3,'timeout_seconds':120},'Medium':{'max_tokens':16384,'max_turns':30,'timeout_seconds':360},'High':{'max_tokens':32768,'max_turns':60,'timeout_seconds':720}}
COUNTS={'spreadsheet':(16,280),'livemath':(8,124),'ucsb':(15,175),'amazon':(10,50),'hotpot_context':(15,300),'hotpot_fullwiki':(15,300),'bigcode':(15,43),'simpleqa':(15,300),'squad':(15,300)}
ARMS=('no_skill','direct_synthesis','skillopt','trace2skill')
MODULES={'simpleqa':'SimpleQA.paper1_final.paper1_simpleqa_final.protocol','squad':'SQuAD.paper1_final.paper1_squad_final.protocol','hotpot_context':'HotpotQA.paper1_final.paper1_hotpotqa_final.protocol','hotpot_fullwiki':'HotpotQA.paper1_final.paper1_hotpotqa_final.protocol','livemath':'LiveMathematicianBench.paper1_final.paper1_livemath_final.protocol','bigcode':'BigCodeBench.paper1_final.paper1_bigcodebench_hard_final.protocol'}
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,default=str)+'\n');os.replace(t,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clone(fn,h):
 ns=dict(fn.__globals__);exec(compile(inspect.getsource(fn).replace('"H2"',repr(h)),inspect.getfile(fn),'exec'),ns);return ns[fn.__name__]
def is_infra(error):return bool(error) and not any(s in error.lower() for s in ('timeout','timed out','budget exhausted','model produced no executable code'))
def setup(a,profile):
 b=copy.deepcopy(BUDGETS[a.budget]);ep=a.endpoint;role='harness_val' if a.phase=='qualification' else 'test';meta={'budget':b,'profile':profile,'harness':a.harness,'arm':a.arm,'repeat':1,'phase':a.phase,'target_model':profile['model_id'],'requested_seed':42,'effective_seed':None,'requested_temperature':0,'effective_temperature':0 if profile['temperature_supported'] else None,'target_endpoint':ep};skills={}
 if a.benchmark in MODULES:
  p=importlib.import_module(MODULES[a.benchmark]);meta['native_config']=copy.deepcopy(p.CONFIG);p.CONFIG['model']=profile['model_id'];p.CONFIG['max_tokens']=b['max_tokens'];p.CONFIG['timeout_seconds']=b['timeout_seconds']
  if 'max_recovery_attempts' in p.CONFIG:p.CONFIG['max_recovery_attempts']=min(3,b['max_turns']-1)
  if a.benchmark=='livemath':
   rows=read(p.SPLIT/('harness_val8' if role=='harness_val' else 'test')/'items.json');run=lambda item,out:p.run_task(item=item,arm=a.arm,harness=a.harness,budget=b,base_url=ep,out=out)
  elif a.benchmark.startswith('hotpot_'):
   import threading
   state=threading.local();original=p.call
   def bounded(*args,**kw):
    if state.calls>=b['max_turns']:raise RuntimeError('task budget exhausted: turn cap')
    state.calls+=1;return original(*args,**kw)
   p.call=bounded;p.CONFIG['max_tool_calls']=min(8,b['max_turns']-1);view=a.benchmark.removeprefix('hotpot_');rows=read(p.SPLIT/view/role/'items.json')
   def run(item,out):state.calls=0;return p.run_task(item,a.arm,view,a.harness,ep,out)
  elif a.benchmark=='simpleqa':
   # H1/H2 do not expose grader feedback, so deferred scoring cannot alter generation.
   rows=read(p.SPLIT/role/'items.json');original_write=p.write_json
   p.grade=lambda *args:('C','DEFERRED_NO_GRADER_CALL',{})
   def pending_write(path,value,**kw):
    if Path(path).name=='result.json' and not value.get('error'):
     value.update(hard=None,attempted=None,grade='PENDING',grader_records=[],grading_status='pending_common_grader')
    return original_write(path,value,**kw)
   p.write_json=pending_write;run=lambda item,out:p.run_task(item,a.arm,a.harness,ep,ep,out)
   meta['grading']='deferred; no grader API or local model needed; return answers for common grading'
  else:
   if a.benchmark=='bigcode':p.EVAL_ENV=Path(os.environ.get('BIGCODEBENCH_EVAL_ENV',ROOT/'.bigcode-eval'));p.PRIVATE=read(p.SPLIT/role/'evaluator_private.json')
   rows=read(p.SPLIT/role/'items.json');run=lambda item,out:p.run_task(item,a.arm,a.harness,ep,out)
  skills=getattr(p,'ARM_PATHS',getattr(p,'SKILLS',{}));meta['effective_config']=p.CONFIG;meta['runner_sha256']=sha(p.__file__)
 elif a.benchmark=='spreadsheet':
  from SpreadsheetBench.paper1_final.paper1_spreadsheet_final import s9 as p
  p._install_budget(b);meta['transport']=p.clean.configure_external_target(ep)
  rows=read(p.VAL16 if role=='harness_val' else ROOT/'SkillBench/datasets/spreadsheetbench/splits/test/items.json')
  locations=read(ROOT/'configs/budget_api/assets.json')['spreadsheet_packages'];package=ROOT/locations[a.arm]
  assert package.is_dir(),f'Missing frozen package: {package}'
  meta['package_files']={str(f.relative_to(package)):sha(f) for f in package.rglob('*') if f.is_file()}
  run=lambda item,out:p.clean.run_task(item=item,harness=a.harness,package=package,out_dir=out)
 elif a.benchmark=='ucsb':
  from SOPBench.paper1_final.paper1_sop_s9 import pipeline as p
  rows=read(ROOT/f'data/ucsb_sop280_methodval20_harnessval15_split/{role}/items.json');handler=p.make_handler(ep.removesuffix('/v1'),b);handler.model_name_huggingface=profile['model_id'];skills=p.ARM_PATHS;skill='' if a.arm=='no_skill' else skills[a.arm].read_text();attempt=clone(p.run_attempt,a.harness)
  def run(item,out):
   selected=attempt(item,handler,skill,b);r=dict(task_id=item['id'],harness=a.harness,arm=a.arm,selected=selected,hard=int(selected['evaluation']['success']),error='');write(out/'result.json',r);return r
 elif a.benchmark=='amazon':
  from AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 import s9 as p
  rows=read(p.base.SPLIT/role/'items.json');skills=p.base.ARM_PATHS;p.base.CONFIG['max_turns']=b['max_turns'];p.base.CONFIG['timeout_seconds']=b['timeout_seconds'];runtime=p.base.resolve_runtime('qwen_vllm',profile['model_id']);runtime.update(max_tokens=b['max_tokens'],s9_max_turns=b['max_turns'],s9_timeout_seconds=b['timeout_seconds']);native=clone(p._run_task_unlocked,a.harness);meta['requested_runtime']=runtime;run=lambda item,out:native(item,a.arm,ep,out,runtime,b)
 else:raise ValueError(a.benchmark)
 expected=COUNTS[a.benchmark][0 if role=='harness_val' else 1];assert len(rows)==expected,(a.benchmark,len(rows),expected)
 if skills:
  meta['frozen_skill_sha256']=hashlib.sha256(b'').hexdigest() if a.arm=='no_skill' else sha(skills[a.arm])
 meta['task_ids']=sorted(str(x.get('id') or x.get('task_id')) for x in rows);assert len(set(meta['task_ids']))==expected;meta['data_sha256']=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
 return rows,run,meta

def main():
 q=argparse.ArgumentParser();q.add_argument('--profile',required=True);q.add_argument('--benchmark',choices=COUNTS,required=True);q.add_argument('--phase',choices=['qualification','test'],required=True);q.add_argument('--harness',choices=['H1','H2'],required=True);q.add_argument('--budget',choices=BUDGETS,required=True);q.add_argument('--arm',choices=ARMS,required=True);q.add_argument('--endpoint',required=True);q.add_argument('--workers',type=int,default=4);q.add_argument('--preflight-only',action='store_true');a=q.parse_args();profile=read(ROOT/f'configs/budget_api/{a.profile}.json')
 rows,run,meta=setup(a,profile);root=ROOT/'runs'/a.profile;dest=root/a.phase/a.benchmark/a.harness/a.budget/a.arm
 meta.update(command=sys.argv,workers=a.workers,adapter_sha256=sha(__file__));print(json.dumps(meta,indent=2),flush=True)
 old=dest/'effective_config.json'
 if old.exists():
  previous=read(old)
  for key in ('budget','profile','harness','arm','data_sha256','frozen_skill_sha256','package_files'):
   assert previous.get(key)==meta.get(key),f'Cannot resume changed {key}: {dest}'
 write(old,meta)
 if a.preflight_only:return
 if a.phase=='test':assert read(root/'qualification'/a.benchmark/'gate.json')['status']=='qualified_interfaces_only'
 start=time.time()
 def one(item):
  tid=str(item.get('id') or item.get('task_id'));out=dest/'tasks'/tid.replace('/','__').replace(':','__');path=out/'result.json'
  if path.exists():return read(path)
  try:return run(item,out)
  except Exception as e:
   r=dict(task_id=tid,hard=0,error=f'{type(e).__name__}: {e}');write(path,r);return r
 results=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for f in as_completed([pool.submit(one,item) for item in rows]):
   results.append(f.result());write(dest/'progress.json',{'done':len(results),'total':len(rows)})
 errors=[r.get('error') for r in results if is_infra(r.get('error',''))];pending=sum(r.get('grading_status')=='pending_common_grader' for r in results)
 summary=dict(status='blocked' if errors else 'rollouts_complete',records=len(results),expected=len(rows),pending_grading=pending,infra_errors=errors,elapsed_seconds=time.time()-start,config_sha256=sha(old));write(dest/'summary.json',summary)
 if errors:raise SystemExit(2)
if __name__=='__main__':main()
