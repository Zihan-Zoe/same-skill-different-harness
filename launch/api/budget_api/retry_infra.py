"""Explicitly archive infrastructure failures after fixing their cause; never filter model failures."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.budget_api.cell import ROOT,is_infra
q=argparse.ArgumentParser();q.add_argument('--profile',required=True);q.add_argument('--apply',action='store_true');a=q.parse_args();root=ROOT/'runs'/a.profile
for p in list(root.glob('*/*/*/*/*/tasks/*/result.json')):
 d=json.loads(p.read_text())
 if is_infra(d.get('error','')):
  print(p)
  if a.apply:
   target=root/'infra_archive'/str(time.time_ns())/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);p.rename(target)
   summary=p.parents[2]/'summary.json'
   if summary.exists():summary.rename(target.with_name('previous_summary.json'))
