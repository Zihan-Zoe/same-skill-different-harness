import numpy as np
import pytest
from paper_router.code import e08,e08_learning as l
from paper_router.code.e05_learning import _kernel_design,_kernel_from_design,predict_kernel,fit_preprocessor,transform_features


def test_related_views_never_cross_family_fold():
    families=[e08.family(s) for s in ['Hotpot Context','Hotpot FullWiki','LiveMath','LiveMath','SQuAD']]
    for inner,held,name in l.family_folds(families):
        assert not {families[i] for i in inner}&{families[i] for i in held}
        if name=='Hotpot':assert set(held)=={0,1}
        if name=='LiveMath':assert set(held)=={2,3}


def test_duplicate_collapse_preserves_weighted_kernel_predictions():
    x=np.array([[1.,np.nan],[1.,np.nan],[3.,4.],[7.,2.]])
    y=np.array([[.1,.8],[.9,.2],[.4,.1],[.6,.7]])
    w=np.array([.5,.5,1.,1.])
    pp=fit_preprocessor(x,[0,1],w);z=transform_features(pp,x)
    direct=_kernel_from_design(*_kernel_design(z,w),y,1.)
    fitted=l.fit_grid(x,y,w)
    np.testing.assert_allclose(predict_kernel(direct,z),l.predict_grid(fitted,x)['1.0'],rtol=1e-10,atol=1e-10)
    assert fitted['unique_rows']==3


def test_other_action_labels_cannot_change_kernel_output():
    x=np.arange(20.).reshape(10,2);y=np.column_stack([np.arange(10.)/10,np.zeros(10)])
    a=l.fit_grid(x,y,np.ones(10));y[:,1]=1000
    b=l.fit_grid(x,y,np.ones(10))
    for lam in a['models']:
        np.testing.assert_allclose(l.predict_grid(a,x)[lam][:,0],l.predict_grid(b,x)[lam][:,0])


def test_unknown_action_uses_declared_legal_fallback():
    assert l.legal_action('unknown',['a','b'],'a')==('a',True)
    assert l.legal_action('b',['a','b'],'a')==('b',False)
    assert l.legal_action('unknown',['b'],'a')==('b',True)
    with pytest.raises(ValueError):l.legal_action('unknown',[],'a')


def test_h3_and_probe_candidate_isolation_keeps_sweep_medium_distinct():
    actions=['Qwen|H1|no_skill|Default','Qwen|H2|skillopt|Default','Qwen|H3|skillopt|Default']
    cases=list(e08.cases('qwen_main',actions))
    assert cases[0][2]==[1] and cases[1][2]==[1,2]
    actions=['Qwen|H1|no_skill|Medium','Qwen|H2|skillopt|High']
    assert list(e08.cases('qwen_budget',actions))[0][2]==[0,1]


def test_target_labels_cannot_change_frozen_decisions():
    case=dict(actions=['a','b'],indices=[0,1],preference=[1,0],fallback='b',
        policies={'joint':dict(kind='factor',coefficient=np.zeros((69,1)).tolist(),basis=[[1.],[-1.]])},
        specs=[dict(id='joint',policy='joint',kind='learned',status='available')])
    target=dict(actions=['a','b'],tasks=['target'],texts=['legal question'],features=np.zeros((4,135)),quality=np.array([[0.,1.]]))
    before=e08.freeze_decisions(case,target,{})
    target['quality']=np.array([[1.,0.]])
    target['gold']='poisoned hidden answer'
    assert e08.freeze_decisions(case,target,{})==before
    assert before[0]['choices']==[1]
