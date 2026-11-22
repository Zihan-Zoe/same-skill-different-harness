"""Supplement V3 with audited benchmarks; preserve its frozen inputs/results."""
from paper_router.code.pipeline import read, write, sha, csv_write
from paper_router.code.paths import REFINEMENT_DIR
from paper_router.code.refine_e02 import dev_records
from paper_router.code.decision_e02 import DEST, CONFIG, gz_rows, compare


def main():
    frozen,dev=dev_records()
    additional=DEST/'cross_model_additional_records.jsonl.gz'
    costpath=REFINEMENT_DIR/'observed_cost_records.jsonl.gz'
    protocol=dict(version='e02-decision-additional-dev-v1',
        base_protocol_sha256=sha((DEST/'decision_freeze.json').read_bytes()),
        additional_records_sha256=sha(additional.read_bytes()),
        additional_audit_sha256=sha((DEST/'cross_model_additional_audit.json').read_bytes()),
        observed_costs_sha256=sha(costpath.read_bytes()),
        reason='Additional shared historical protocols and call fields audited; no new outcome-dependent tuning',
        methods='same prior_repeats=2, same penalties, same splits and bootstrap as V3',
        missing_token_benchmarks=['Spreadsheet','UCSB SOP'],
        cross_model_benchmarks=['BigCode','UCSB SOP'],
        cost='observed returned calls only; not dollars, compute or end-to-end resources')
    path=DEST/'additional_freeze.json'
    if path.exists() and read(path)!=protocol:
        raise ValueError('Additional inputs changed after freeze')
    write(path,protocol)
    source_costs={r['source']:r for r in gz_rows(costpath)}
    missing=[]
    for split,rows in dev.items():
        for r in rows:
            if r['benchmark'] not in protocol['missing_token_benchmarks']:continue
            c=source_costs[r['source']]
            if c['source_sha256']!=r['source_sha256']:raise ValueError('Cost source changed')
            missing.append(dict(r,split=split,cost=c['observed_returned_calls']))
    cross=[dict(r,cost=r['returned_calls']) for r in gz_rows(additional)]
    if any(r['split'] not in ('train','validation') for r in cross):raise ValueError('Protected score reached extension')
    scopes=[('qwen_missing_token_calls',missing),('cross_model_calls',cross),
            ('qwen_only_matched_calls',[r for r in cross if r['model']=='Qwen'])]
    results=[];contrasts=[];coverage=[]
    for scope,rows in scopes:
        for bench in sorted({r['benchmark'] for r in rows}):
            rs,cs,status=compare(scope,bench,'all',[r for r in rows if r['benchmark']==bench],
                'observed_returned_model_calls',CONFIG['cross_model_call_penalties'])
            results.extend(rs);contrasts.extend(cs);coverage.append(status)
            print(scope,bench,status['status'],flush=True)
    csv_write(DEST/'additional_three_references.csv',results)
    csv_write(DEST/'additional_paired_contrasts.csv',contrasts)
    csv_write(DEST/'additional_comparison_coverage.csv',coverage)


if __name__=='__main__':main()
