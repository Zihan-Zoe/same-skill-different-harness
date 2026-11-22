"""Check public E06 report data, plot points, links, and frozen source hashes."""
import csv
import json
from pathlib import Path
import re

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.pipeline import read, write, sha


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run():
    source, report = RESULTS_DIR/'E06', REPORT_DIR/'E06'
    summary = read(report/'report_summary.json')
    table = rows(source/'evidence_scaling.csv')
    lookup = {(r['portfolio'],r['policy'],r['model'],r['k']):r for r in table if r['subgroup']=='all'}
    count = 0
    for point in rows(report/'quality_figure_data.csv'):
        key = (point['portfolio'],point['policy'],'',point['k'])
        row = lookup.get(key,lookup.get(key[:3]+('',)))
        assert row is not None
        assert np.isclose(float(point['quality_percent']),100*float(row['quality']))
        count += 1
    for point in rows(report/'frontier_figure_data.csv'):
        row = lookup[point['portfolio'],point['policy'],point['model'],point['k']]
        assert np.isclose(float(point['quality']),float(row['quality']))
        assert np.isclose(float(point['total_tokens']),float(row['actual_total_tokens']))
    for point in rows(report/'regret_figure_data.csv'):
        key = (point['portfolio'],point['policy'],'',point['k'])
        row = lookup.get(key,lookup.get(key[:3]+('',)))
        assert np.isclose(float(point['quality_regret']),float(row['quality_regret']))
    for filename in source.glob('*.csv'):
        if (report/filename.name).exists():
            assert filename.read_bytes()==(report/filename.name).read_bytes()
    for stem in summary['figure_pairs']:
        for suffix in ('.png','.svg'):
            assert (report/(stem+suffix)).stat().st_size>100
    links=0
    for path in [*report.glob('*.md'),ROOT/'paper_router/report/dated/20260909/paper_router_e06_analysis.md']:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            assert (path.parent/target.split('#')[0]).exists(), (path,target)
            links += 1
    assert read(source/'validation.json')['status']=='passed'
    for path,digest in read(source/'implementation_freeze.json').items():
        assert sha((ROOT/path).read_bytes())==digest
    result=dict(status='passed',quality_points_checked=count,figure_pairs=len(summary['figure_pairs']),
        local_links_checked=links,source_csv_copies_identical=True,regret_frontier_points_match_source=True,
        source_validation_passed=True,production_freeze_unchanged=True,
        renderer_sha256=sha((ROOT/'paper_router/code/report_e06.py').read_bytes()))
    write(report/'report_validation.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
