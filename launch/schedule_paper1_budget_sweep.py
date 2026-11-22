"""Persistent four-to-two GPU scheduler; one benchmark/repeat lane per GPU.

Existing S9 H2 for Spreadsheet/LiveMath/UCSB/Amazon are never re-run.
The conservative queue includes LiveMath H1 Medium until full equivalence is proven.
"""
from __future__ import annotations
import argparse, datetime, fcntl, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
from run_paper1_budget_cell import OUT,ROOT,ARMS,BUDGETS,FAILURE_POLICY_VERSION,read,write
BENCHES=('simpleqa','squad','hotpot_context','hotpot_fullwiki','livemath','spreadsheet','ucsb','amazon','bigcode')
EXISTING=('livemath','spreadsheet','ucsb','amazon')
WORKERS={'livemath':24,'spreadsheet':16,'ucsb':15,'amazon':24,'bigcode':2,'simpleqa':15,'squad':15,'hotpot_context':15,'hotpot_fullwiki':15}
UV=['uv','run','--no-sync','python']
def proc_identity(pid):
 try:
  fields=Path(f'/proc/{pid}/stat').read_text().split()
  return None if fields[2]=='Z' else fields[21]
 except FileNotFoundError:return None
def stop(info,group=False):
 pid=info['pid']
 if proc_identity(pid)!=info.get('identity'):return
 try:
  (os.killpg if group else os.kill)(pid,signal.SIGTERM)
 except ProcessLookupError:pass
 time.sleep(.5)
 if proc_identity(pid)==info.get('identity'):
  try:(os.killpg if group else os.kill)(pid,signal.SIGKILL)
  except ProcessLookupError:pass

def watchdog():
 cfg=read(OUT/'schedule_config.json')
 while time.time()<cfg['shrink_at_epoch']:time.sleep(min(5,cfg['shrink_at_epoch']-time.time()))
 write(OUT/'drain_requested.json',dict(time=time.time(),draining_gpus=[2,3],policy='finish current repeat; no new repeat assignments'))

class AdoptedProcess:
 def __init__(self,info):self.info=info;self.pid=info['pid']
 def poll(self):return None if proc_identity(self.pid)==self.info['identity'] else 0
 def wait(self):
  while self.poll() is None:time.sleep(.1)
  return 0

def config():
 path=OUT/'schedule_config.json'
 if not path.exists():
  # Fixed deadline from the start of the user's allocation request, including setup.
  start=1788851901
  write(path,dict(start_epoch=start,shrink_at_epoch=start+8*3600,initial_gpus=[0,1,2,3],retained_gpus=[0,1],
   allocation='one benchmark x repeat lane per GPU; fourth GPU can run another benchmark repeat',budgets=BUDGETS,
   reuse='all existing four benchmark H2 Low/Medium/High; no native-Medium relabeling',
   test_cells=504,test_executions=112140,model='Qwen/Qwen3.5-9B',model_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
   runtime=dict(vllm='0.23.0+cu129',dtype='bfloat16',tensor_parallel_size=1,max_model_len=65536,max_num_seqs=24,gpu_memory_utilization=.9,seed=42,tool_call_parser='qwen3_xml',enable_auto_tool_choice=True),
   env_overrides=dict(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_USE_FLASHINFER_SAMPLER='0'),
   bigcode='historical v1 code from 7dcc253 and saved S0 config; isolated frozen source to preserve existing H2 protocol comparison'))
 return read(path)
def jobs(bench,phase,repeat):
 return [dict(benchmark=bench,phase=phase,repeat=repeat,harness=h,budget=b,arm=a) for h in (('H1',) if bench in EXISTING else ('H1','H2')) for b in BUDGETS for a in ARMS]
def path(job):return OUT/job['phase']/job['benchmark']/job['harness']/job['budget']/f"repeat_{job['repeat']}"/job['arm']/'summary.json'
def complete(job):
 p=path(job)
 return p.exists() and read(p)['status']=='complete'
def server(gpu,allowed_gpus=None):
 if allowed_gpus is not None and gpu not in allowed_gpus:
  raise ValueError(f'GPU {gpu} is outside the explicitly allowed pool {allowed_gpus}')
 old=OUT/f'gpu{gpu}_server.json'
 if old.exists():
  info=read(old)
  if proc_identity(info['pid'])==info['identity']:return AdoptedProcess(info),info
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PORT=str(8100+gpu),HOST='127.0.0.1',MAX_MODEL_LEN='65536',MAX_NUM_SEQS='24',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_USE_FLASHINFER_SAMPLER='0',MODEL_ID='Qwen/Qwen3.5-9B',MODEL_REVISION='c202236235762e1c871ad0ccb60c8ee5ba337b9a',MODEL_DIR=str(ROOT/'models/Qwen3.5-9B'),VENV_DIR=str(ROOT/'.venv-vllm-cu129'),HF_HOME=str(ROOT/'.hf_home'))
 log=(OUT/f'vllm_gpu{gpu}.log').open('a');cmd=['bash','scripts/serve_paper1_qwen35_9b.sh','serve'];p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close()
 info=dict(pid=p.pid,identity=proc_identity(p.pid),gpu=gpu,command=cmd,environment={k:env[k] for k in ('CUDA_VISIBLE_DEVICES','PORT','HOST','MAX_MODEL_LEN','MAX_NUM_SEQS','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','VLLM_USE_FLASHINFER_SAMPLER','MODEL_ID','MODEL_REVISION','MODEL_DIR','VENV_DIR','HF_HOME')});write(OUT/f'gpu{gpu}_server.json',info);return p,info
def ready(gpu):
 try:
  with urllib.request.urlopen(f'http://127.0.0.1:{8100+gpu}/v1/models',timeout=2) as r:return any(x['id']=='Qwen/Qwen3.5-9B' for x in json.load(r)['data'])
 except Exception:return False

def startup_pool(gpus,cfg,prior):
 if gpus is not None:
  if not gpus or len(set(gpus))!=len(gpus) or any(g<0 or g>7 for g in gpus):
   raise ValueError('Specify a nonempty unique list of physical GPU indices 0..7')
  pool=list(gpus)
  outside=[g for g,info in prior.get('running',{}).items()
           if int(g) not in pool and proc_identity(info['pid'])==info.get('identity')]
  if outside:raise RuntimeError(f'Live workers outside requested GPU pool: {outside}; refusing to adopt or stop them')
  return pool
 return [0,1]+[g for g in (2,3) if time.time()<cfg['shrink_at_epoch'] or str(g) in prior.get('leases',{})]

def resumed_blocks(blocked,resume):
 # Reconciliation must have validated every task in the failed cell first.
 # Other infrastructure failures stay blocked; never blindly clear the queue.
 remaining={};released={}
 for bench,info in blocked.items():
  summary_path=path(info['job'])
  summary=read(summary_path) if summary_path.exists() else {}
  if (resume and summary.get('status')=='complete'
      and summary.get('failure_policy_version')==FAILURE_POLICY_VERSION
      and not summary.get('infra_errors') and not summary.get('missing_records')
      and not summary.get('unexpected_task_directories')):
   released[bench]=info
  else:remaining[bench]=info
 return remaining,released

def main(gpus=None,resume_terminal_failures=False,preflight_only=False):
 OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cfg=config()
 prior=read(OUT/'scheduler_status.json') if (OUT/'scheduler_status.json').exists() else {}
 startup_gpus=startup_pool(gpus,cfg,prior)
 blocked,released=resumed_blocks(prior.get('blocked',{}),resume_terminal_failures)
 effective=dict(time=time.time(),command=sys.argv,mode='resume_existing_sweep',
  explicit_gpu_pool=gpus,allowed_gpus=startup_gpus,
  resume_terminal_failures=resume_terminal_failures,cleared_blocks=released,
  remaining_blocks=blocked,historical_schedule_config=cfg,
  overrides=dict(gpu_pool=gpus,failure_handling='terminal target context exhaustion; original scores retained'),
  preserve='model snapshot, task splits, skill sources, budgets, context length, completed results')
 print(json.dumps(effective,indent=2),flush=True)
 write(OUT/'resume_effective_config.json',effective)
 if preflight_only:return
 if resume_terminal_failures:
  write(OUT/f'scheduler_status.before_resume.{time.time_ns()}.json',prior)
 if (OUT/'finished.json').exists():
  (OUT/'finished.json').rename(OUT/f'finished.before_resume.{time.time_ns()}.json')
 env=dict(os.environ,UV_CACHE_DIR='/tmp/paper1-audit-uv-cache',PYTHONUNBUFFERED='1')
 # Backend-affecting legacy environment overrides must not leak into a new run.
 for key in list(env):
  if key.startswith(('QWEN_','PAPER1_MODEL_')) or key=='BIGCODEBENCH_EVAL_ENV':env.pop(key)
 if gpus is None:
  watchlog=(OUT/'watchdog.log').open('a');subprocess.Popen(UV+[str(Path(__file__).resolve()),'--watchdog'],cwd=ROOT,env=env,stdout=watchlog,stderr=subprocess.STDOUT,start_new_session=True);watchlog.close()
 servers={g:server(g,allowed_gpus=startup_gpus) for g in startup_gpus}
 workers={};leases={};attempts={}
 previous=OUT/'scheduler_status.json'
 if previous.exists():
  leases={int(g):tuple(v) for g,v in prior.get('leases',{}).items() if int(g) in startup_gpus}
  for g,info in prior.get('running',{}).items():
   if int(g) in startup_gpus:workers[int(g)]=(AdoptedProcess(info),info['job'],info)
 groups=[(b,'qualification',1) for b in BENCHES]+[(b,'test',r) for b in BENCHES for r in (1,2,3)]
 try:
  while True:
   shrunk=gpus is None and time.time()>=cfg['shrink_at_epoch']
   if shrunk:
    for gpu in (2,3):
     if gpu in leases and all(complete(j) for j in jobs(*leases[gpu])) and gpu not in workers:leases.pop(gpu)
     if gpu not in leases and gpu not in workers and gpu in servers:
      stop(servers[gpu][1],group=True);servers.pop(gpu)
      write(OUT/f'gpu{gpu}_released.json',dict(time=time.time(),reason='current repeat completed after drain deadline'))
   allowed=[g for g in startup_gpus if g in servers]
   for gpu,(process,job,info) in list(workers.items()):
    rc=process.poll()
    if rc is None:continue
    workers.pop(gpu)
    if rc!=0 or not complete(job):
     key=str(path(job));attempts[key]=attempts.get(key,0)+1
     if attempts[key]>=2:blocked[job['benchmark']]=dict(job=job,exit_code=rc,log=info['log']);leases.pop(gpu,None)
   for gpu in allowed:
    if gpu in workers:continue
    if gpu not in servers or servers[gpu][0].poll() is not None:
     raise RuntimeError(f'vLLM server died on GPU {gpu}; inspect log')
    if not ready(gpu):continue
    if gpu in leases and all(complete(j) for j in jobs(*leases[gpu])):leases.pop(gpu)
    if gpu not in leases and not (shrunk and gpu in (2,3)):
     for group in groups:
      bench,phase,repeat=group
      if bench in blocked or group in leases.values() or all(complete(j) for j in jobs(*group)):continue
      if phase=='test' and not all(complete(j) for j in jobs(bench,'qualification',1)):continue
      leases[gpu]=group;break
    if gpu not in leases:continue
    job=next(j for j in jobs(*leases[gpu]) if not complete(j));cmd=UV+['scripts/run_paper1_budget_cell.py']
    for key,value in job.items():cmd.extend(['--'+key,str(value)])
    cmd+=['--endpoint',f'http://127.0.0.1:{8100+gpu}/v1','--workers',str(WORKERS[job['benchmark']])]
    logpath=path(job).parent/'worker.log';logpath.parent.mkdir(parents=True,exist_ok=True);log=logpath.open('a')
    process=subprocess.Popen(cmd,cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();info=dict(pid=process.pid,identity=proc_identity(process.pid),gpu=gpu,job=job,command=cmd,log=str(logpath));write(OUT/f'gpu{gpu}_worker.json',info);workers[gpu]=(process,job,info)
   finished=sum(all(complete(j) for j in jobs(*g)) for g in groups)
   write(OUT/'scheduler_status.json',dict(time=time.time(),allowed_gpus=allowed,draining_gpus=[g for g in (2,3) if shrunk and g in servers],shrink_at_epoch=cfg['shrink_at_epoch'],running={g:v[2] for g,v in workers.items()},leases=leases,blocked=blocked,completed_groups=finished,total_groups=len(groups)))
   pending=[g for g in groups if g[0] not in blocked and not all(complete(j) for j in jobs(*g))]
   if not pending and not workers:break
   time.sleep(5)
 finally:
  for p,j,info in workers.values():stop(info,group=True)
  for p,info in servers.values():stop(info,group=True)
 write(OUT/'finished.json',dict(time=time.time(),status='blocked' if blocked else 'complete',blocked=blocked))
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--watchdog',action='store_true')
 q.add_argument('--gpus',nargs='+',type=int,help='Fixed physical GPU pool; disables the historical four-to-two schedule')
 q.add_argument('--resume-terminal-failures',action='store_true',help='Clear only reconciled, complete blocked cells')
 q.add_argument('--preflight-only',action='store_true',help='Print/save resolved configuration without starting any GPU process')
 a=q.parse_args()
 if a.watchdog:watchdog()
 else:main(a.gpus,a.resume_terminal_failures,a.preflight_only)
