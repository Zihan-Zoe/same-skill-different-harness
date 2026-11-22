import argparse, json
from pathlib import Path
from .common import DEFAULT_ROOT, freeze_s0, freeze_s1
from .s4 import main as s4_main
from .s9 import main as s9_main

def main():
    p=argparse.ArgumentParser(); p.add_argument("phase",choices=("S0","S1","S4","S9")); args, rest=p.parse_known_args()
    if args.phase == "S4": return s4_main(rest)
    if args.phase == "S9": return s9_main(rest)
    q=argparse.ArgumentParser(); q.add_argument("action",choices=("freeze","import")); q.add_argument("--root",type=Path,default=DEFAULT_ROOT); x=q.parse_args(rest)
    result=freeze_s0(x.root) if args.phase=="S0" else freeze_s1(x.root)
    print(json.dumps(result,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
