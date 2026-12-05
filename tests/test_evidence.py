"""Ensure every reported aggregate is grounded in matched per-scene outcomes."""
import json, statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def test_paired_planner_results():
    raw=[]; pure=[]; rescues=regressions=0; shared=None
    for seed in range(101,106):
        d=json.loads((R/f'evidence/planning_seed{seed}.json').read_text())['results']
        assert set(d)=={'pure_bc','raw'}
        a={e['scene']:e for e in d['pure_bc']};b={e['scene']:e for e in d['raw']}
        assert set(a)==set(b)==set(range(1340000,1340100))
        hashes={k:a[k]['initial_hash'] for k in a}
        assert all(hashes[k]==b[k]['initial_hash'] for k in a)
        if shared is not None:assert hashes==shared
        shared=hashes
        pure.append(sum(e['success'] for e in a.values()));raw.append(sum(e['success'] for e in b.values()))
        rescues+=sum(b[k]['success'] and not a[k]['success'] for k in a)
        regressions+=sum(a[k]['success'] and not b[k]['success'] for k in a)
    assert pure==[73,65,70,65,59] and raw==[75,56,65,74,56]
    assert (rescues,regressions)==(51,57)
def test_only_declared_training_components():
    for method in ['bc_rnn','temporal_bc','svreg']:
        d=json.loads((R/f'configs/{method}.json').read_text())
        assert d['train']['num_epochs']==300
        assert d['experiment']['epoch_every_n_steps']==100
        assert d['train']['pad_seq_length'] is True
        assert d['train']['data']=='DATASET'
    assert len(json.loads((R/'configs/target_demos.json').read_text()))==80
