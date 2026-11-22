"""Fail-closed sequential continuation; E08 must finish before E09--E11 calls."""
import os,subprocess,time,json
from pathlib import Path
from paper_router.code import e07 as b,e08_live
D=b.RESULTS_DIR/'E08_E11_sequence'

def run_module(module,*args):
    cmd=['uv','run','--no-sync','python','-m','paper_router.code.'+module,*args]
    b.save(D/'status.json',dict(status='running',module=module,args=args,updated_unix=time.time()))
    log=D/(module+'_'+'_'.join(args)+'.log');log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:subprocess.run(cmd,cwd=b.ROOT,env=os.environ,stdout=f,stderr=subprocess.STDOUT,check=True)

def run():
    b.save(D/'protocol.json',dict(order=['E08 live completion','E08 audits/reports','E09','E10','E11'],gpu=0,final_test_locked=True,
        conditional_scope='E09 max1; E10 stateless QA checkpoint branches; E11A bounded probes. E11B unavailable without audited API credentials/cost adapters. No silent skip or invented completed measurements.'))
    while not (e08_live.DEST/'complete.json').exists():
        b.save(D/'status.json',dict(status='waiting_for_E08',updated_unix=time.time(),progress=b.read(e08_live.DEST/'progress.json') if (e08_live.DEST/'progress.json').exists() else None))
        # Check the E08 worker PID registered by launcher, not GPU process alone.
        pid=int((D/'e08_worker_pid.txt').read_text())
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError('E08 worker exited without complete results; reconcile before continuing')
        time.sleep(20)
    run_module('audit_e08_followups','E08');run_module('report_e08_followups','E08');run_module('publish_e08_followups')
    for stage in ('E09','E10','E11'):
        if not (b.RESULTS_DIR/stage/'complete.json').exists():run_module('e09_e11_live',stage)
        run_module('audit_e08_followups',stage);run_module('report_e08_followups',stage);run_module('publish_e08_followups')
    if not (b.RESULTS_DIR/'E11/short_prefix_v2/complete.json').exists():run_module('e11_short_prefix','run')
    run_module('e11_short_prefix','report');run_module('report_e08_followups','overview');run_module('publish_e08_followups')
    b.save(D/'status.json',dict(status='completed_available_scope',updated_unix=time.time(),remaining='E11B alternative-model cost-matched probe experiment unavailable; E08 online coverage2/9; E09 kmax1 only'))

if __name__=='__main__':
    try:run()
    except Exception as exc:
        b.save(D/'failure.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()));raise
