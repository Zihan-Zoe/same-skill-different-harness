"""Link existing inputs without copying datasets, skills, models, or results."""
import argparse,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path,required=True);q.add_argument('--spreadsheet-packages',type=Path);a=q.parse_args();w=a.workspace.resolve()
 links={'data':w/'data','SkillBench/datasets':w/'SkillBench/datasets','outputs/evolution':w/'outputs/evolution','external/SOP-Bench':w/'external/SOP-Bench'}
 candidates=[w/'SpreadsheetBench/paper1_final/paper1_spreadsheet_final/qualification/VAL16/S1/frozen_packages',w/'outputs/paper1_final/spreadsheetbench/qwen35_9b_seed42_eval42_repeat3_final_v3/S1/frozen_packages']
 packages=a.spreadsheet_packages or next((p for p in candidates if p.is_dir()),None)
 if packages is None:raise SystemExit('Use --spreadsheet-packages to point to the existing four frozen package directories')
 links['assets/spreadsheet_packages']=packages.resolve()
 for name,source in links.items():
  if not source.is_dir():raise SystemExit(f'Missing existing input directory: {source}')
  dest=ROOT/name;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists() or dest.is_symlink():
   if dest.resolve()!=source.resolve():raise SystemExit(f'Refusing to replace {dest}; inspect the existing path')
  else:dest.symlink_to(source,target_is_directory=True)
  print(f'{name} -> {source}')
if __name__=='__main__':main()
