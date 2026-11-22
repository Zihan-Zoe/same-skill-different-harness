#!/usr/bin/env python3
"""Convert native method rollouts into Trace2Skill trajectory Markdown."""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--rollout-dir",type=Path,required=True); p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args(); rows=json.loads((a.rollout_dir/"rollouts.json").read_text()); a.out_dir.mkdir(parents=True,exist_ok=True)
    mapping={}; counts={"success":0,"failure":0}
    for i,row in enumerate(rows,1):
        task=str(row["id"]); short=f"p{i:03d}{hashlib.sha256(task.encode()).hexdigest()[:8]}"; mapping[short]=task
        ok=bool(row.get("hard")); outcome="SUCCEED" if ok else "FAILED"; counts["success" if ok else "failure"]+=1
        source=Path(str(row.get("trajectory_path", ""))); payload=json.loads(source.read_text()) if source.is_file() else row
        text=[f"# Chat History: {task}","",f"Task: {row.get('task_description','')}","","## TRAJECTORY",json.dumps(payload,ensure_ascii=False,indent=2),"","## RESULT",outcome,""]
        (a.out_dir/f"native_agent_{short}_{outcome}.md").write_text("\n".join(text))
    manifest={"source":str(a.rollout_dir.resolve()),"counts":counts,"short_id_to_task_id":mapping}
    (a.out_dir/"log_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n"); print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
