"""Plan or run all 9 views x H1/H2 x 3 budgets x 4 arms, exactly one repeat."""
import argparse,csv,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.budget_api.cell import ROOT,COUNTS,BUDGETS,ARMS,read,write
PROFILES=('sonnet46','sonnet5','gpt56')
def matrix(profile):return [dict(profile=profile,benchmark=b,harness=h,budget=k,arm=a,repeat=1,tasks=n[1]) for b,n in COUNTS.items() for h in ('H1','H2') for k in BUDGETS for a in ARMS]
def main():
 q=argparse.ArgumentParser();q.add_argument('--profile',choices=PROFILES,required=True);q.add_argument('--execute',action='store_true');q.add_argument('--port',type=int,default=9300);q.add_argument('--workers',type=int,default=4);q.add_argument('--benchmark',choices=COUNTS);a=q.parse_args();jobs=matrix(a.profile)
 if a.benchmark:jobs=[j for j in jobs if j['benchmark']==a.benchmark]
 root=ROOT/'runs'/a.profile;write(root/'matrix.json',jobs)
 print(json.dumps({'profile':a.profile,'test_cells':len(jobs),'test_executions':sum(j['tasks'] for j in jobs),'repeat':1,'execute':a.execute}),flush=True)
 if not a.execute:return
 snapshot=root/'profile_snapshot.json';profile=read(ROOT/f'configs/budget_api/{a.profile}.json')
 if snapshot.exists() and read(snapshot)!=profile:raise RuntimeError('Profile changed; use a separate output directory')
 write(snapshot,profile)
 # Fail before any paid calls if the installed code/input hash check fails.
 subprocess.run(['uv','run','--no-sync','python','scripts/budget_api/verify.py'],cwd=ROOT,check=True)
 env=dict(os.environ,PYTHONUNBUFFERED='1');bridge_log=(root/'bridge.log').open('a');bridge=subprocess.Popen(['uv','run','--no-sync','python','scripts/budget_api/bridge.py','--profile',a.profile,'--port',str(a.port)],cwd=ROOT,env=env,stdout=bridge_log,stderr=subprocess.STDOUT)
 ep=f'http://127.0.0.1:{a.port}/v1'
 try:
  for _ in range(60):
   if bridge.poll() is not None:raise RuntimeError('Bridge startup failed; inspect bridge.log')
   try:
    with urllib.request.urlopen(ep+'/models',timeout=1) as r:assert json.load(r)['data'][0]['id']==read(ROOT/f'configs/budget_api/{a.profile}.json')['model_id']
    break
   except Exception:time.sleep(1)
  else:raise RuntimeError('Bridge not ready')
  for bench in dict.fromkeys(j['benchmark'] for j in jobs):
   subset=[j for j in jobs if j['benchmark']==bench]
   for phase in ('qualification','test'):
    for job in subset:
     d=root/phase/bench/job['harness']/job['budget']/job['arm'];summary=d/'summary.json'
     if summary.exists() and read(summary)['status']=='rollouts_complete':continue
     cmd=['uv','run','--no-sync','python','scripts/budget_api/cell.py','--profile',a.profile,'--phase',phase,'--endpoint',ep,'--workers',str(a.workers)]
     for key in ('benchmark','harness','budget','arm'):cmd+=['--'+key,job[key]]
     d.mkdir(parents=True,exist_ok=True)
     write(root/'status.json',{'phase':phase,'job':job,'command':cmd,'time':time.time()})
     with (d/'worker.log').open('a') as log:subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if phase=='qualification':write(root/phase/bench/'gate.json',{'status':'qualified_interfaces_only','performance_used_for_tuning':False,'test_access':False,'cells':24})
  write(root/'finished.json',{'status':'rollouts_complete_pending_simpleqa_grading','test_cells':len(jobs),'repeat':1})
 finally:bridge.terminate();bridge.wait();bridge_log.close()
if __name__=='__main__':main()
