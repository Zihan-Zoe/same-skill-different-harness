"""Expansion partition and TRAIN-modal controls cannot use evaluation predictions."""
import random
import pytest
from paper_router.code import e07_expand as expand
from paper_router.code import e07


def test_modal_tie_uses_frozen_action_order():
    assert expand.modal({'b':2,'a':2},['a','b'])=='a'
    assert expand.modal({'b':3,'a':2},['a','b'])=='b'
    with pytest.raises(ValueError):expand.modal({'gold':1},['a','b'])


def test_modal_selection_ignores_text_and_probe():
    bundle={'train_modal_controls':{'train_modal_k1':{'action':'fixed'}}}
    for text in ('short','unrelated long text '*50):
        a,_=expand.selected_action(bundle,'train_modal_k1',text,random.Random(42),[{'irrelevant':'ignored'}])
        assert a=='fixed'


def test_all_remaining_dev_and_roster():
    cfg=e07.read(expand.DEST/'protocol.json')
    pilot=e07.read(e07.RESULTS_DIR/'E07/private/task_schedule.json')
    schedule=e07.read(expand.DEST/'private/task_schedule.json')
    assert len(schedule)==83
    assert not {(r['benchmark'],r['task_id']) for r in pilot}&{(r['benchmark'],r['task_id']) for r in schedule}
    roster=e07.read(e07.CODE_DIR/'comparison_strategies_v2.json')['strategies']
    av=e07.read(expand.DEST/'availability.json')
    for b in e07.BENCHES:
        assert {r['id'] for r in roster}<={r['policy'] for r in av if r['benchmark']==b}
        bundle,tasks,_,_,_=expand.expanded_sources(b)
        assert len(tasks)==cfg['coverage'][b]['tasks']
        for control in bundle['train_modal_controls'].values():
            assert control['action']==expand.modal(control['prediction_counts'],bundle['actions'])
            assert sum(control['prediction_counts'].values())==control['train_tasks']*control['predictions_per_task']
            assert control['labels_used'] is False
