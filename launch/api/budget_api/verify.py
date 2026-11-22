"""Verify immutable code and collaborator-supplied assets before paid calls."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 problems=[]
 for manifest in ('CODE_MANIFEST.json','configs/budget_api/expected_inputs.json'):
  for name,expected in json.loads((ROOT/manifest).read_text()).items():
   p=ROOT/name
   if not p.is_file():problems.append('missing '+name)
   elif sha(p)!=expected:problems.append('hash mismatch '+name)
 if problems:raise SystemExit('\n'.join(problems))
 print('Code, split, frozen skill, and reference asset hashes verified. No API request was made.')
if __name__=='__main__':main()
