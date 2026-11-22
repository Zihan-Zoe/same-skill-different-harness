"""Verify raw output IDs/counts before archiving API results for return."""
import argparse,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 q=argparse.ArgumentParser();q.add_argument('--profile',choices=['sonnet46','sonnet5','gpt56'],required=True);a=q.parse_args();root=ROOT/'runs'/a.profile
 summaries=list((root/'test').glob('*/*/*/*/summary.json'));records=0;pending=0;problems=[]
 for p in summaries:
  summary=json.loads(p.read_text());config=json.loads((p.parent/'effective_config.json').read_text());raw=[json.loads(f.read_text()) for f in (p.parent/'tasks').glob('*/result.json')];ids=[str(r['task_id']) for r in raw];records+=len(raw);pending+=sum(r.get('grading_status')=='pending_common_grader' for r in raw)
  if sorted(ids)!=config['task_ids'] or len(set(ids))!=len(ids) or len(raw)!=summary['expected']:problems.append(str(p.parent.relative_to(root)))
 complete=len(summaries)==216 and records==44928 and not problems and all(json.loads(p.read_text())['status']=='rollouts_complete' for p in summaries)
 report={'profile':a.profile,'repeat':1,'complete_rollout_matrix':complete,'cells':len(summaries),'expected_cells':216,'records':records,'expected_records':44928,'pending_grading':pending,'scoring_complete':complete and pending==0,'invalid_raw_cells':problems}
 root.mkdir(parents=True,exist_ok=True);(root/'RETURN_STATUS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
 output=ROOT/f'budget_sweep_{a.profile}_repeat1_outputs.tar.gz'
 with tarfile.open(output,'w:gz') as tar:
  for p in sorted(root.rglob('*')):
   if p.is_file() and not p.is_symlink():tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 print(output)
if __name__=='__main__':main()
