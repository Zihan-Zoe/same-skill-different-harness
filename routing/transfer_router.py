"""Use a frozen E08 source-family model on legal task text/probe features.

This returns a bound semantic recipe; target execution uses its native harness.
The caller supplies a legal catalog, never correctness or future trajectories.
"""
from paper_router.code import e08 as e
from paper_router.code import e08_learning as learn
from paper_router.code.e06_inputs import evidence_features
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e03_features import vectorize
import numpy as np


def route(entry,text,legal_actions,policy='shared_k0',visible_probe=None):
    if not isinstance(text,str) or not text.strip():raise ValueError('Nonempty task text required')
    if policy not in e.POLICIES:raise ValueError('Unknown frozen learned policy')
    if policy=='shared_k1' and visible_probe is None:raise ValueError('k1 requires one legal visible probe')
    for field in ('model','kernel'):
        path=e.ROOT/entry[field+'_path']
        if e.io.sha(path.read_bytes())!=entry[field+'_sha256']:raise ValueError('Frozen model SHA mismatch')
    case=e.io.read(e.ROOT/entry['model_path']);kernels=e.io.read(e.ROOT/entry['kernel_path'])
    probe=features_from_visible(visible_probe) if visible_probe is not None else None
    # Repeat the same observation only to conform to the offline three-rotation
    # batch layout; this is one probe, not three calls or three independent data.
    features=np.asarray([evidence_features(text,[])]+[evidence_features(text,[probe] if probe is not None else [])]*3)
    predictions=dict(text=learn.predict_grid(kernels['text'],vectorize([text])),shared01=learn.predict_grid(kernels['shared01'],features))
    choice=int(learn.select(case,policy,[text],features,predictions)[0])
    requested=case['actions'][choice]
    selected,fallback=learn.legal_action(requested,list(legal_actions),case['fallback'])
    return dict(action=selected,requested=requested,fallback=fallback,policy=policy,
        probe_count=int(policy=='shared_k1'),execution_mode='restart',
        scope='E08 semantic recipe transfer; bind target native harness/skill artifact',labels_used=False)
