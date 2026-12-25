"""Compare every tested mutant/input pair, keeping a cached audit per pair."""
import csv
import json
from pathlib import Path

def compare_pair(folder,rep):
    path=folder/('comparison_%d.json'%rep)
    import numpy as np
    a=folder/('vanilla_%d.json'%rep)
    b=folder/('memo_%d.json'%rep)
    if not (a.exists() and b.exists()):return None
    if path.exists() and path.stat().st_mtime_ns >= max(a.stat().st_mtime_ns, b.stat().st_mtime_ns):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    va,me=json.loads(a.read_text()),json.loads(b.read_text())
    for key in ('model_sha256', 'dataset_sha256', 'archive_sha256'):
        if key in va or key in me:
            if va.get(key) != me.get(key):
                raise AssertionError('Methods used different inputs: ' + key)
    ha=json.loads((folder/('vanilla_%d_audit.json'%rep)).read_text())
    hb=json.loads((folder/('memo_%d_audit.json'%rep)).read_text())
    if set(ha)!=set(hb):raise AssertionError('Different mutant sets')
    if len(ha)!=va['mutants'] or va['tested']!=va['mutants'] or me['tested']!=va['mutants']:
        raise AssertionError('Some mutants were not tested')
    test_count = va.get('test_count', 10000)
    if me.get('test_count', 10000) != test_count:
        raise AssertionError('Methods used different test sample counts')
    mismatch=0;count=0
    with np.load(folder/('vanilla_%d_labels.npz'%rep)) as x,np.load(folder/('memo_%d_labels.npz'%rep)) as y:
        if set(x.files)!=set(y.files) or set(x.files)!=set(ha):raise AssertionError('Audit IDs differ')
        for uid in x.files:
            if x[uid].shape!=(test_count,) or y[uid].shape!=(test_count,):raise AssertionError('Test sample count differs')
            mismatch+=int(np.count_nonzero(x[uid]!=y[uid]));count+=len(x[uid])
    row=dict(model=va['model'],seed=va['seed'],generation=va['generation'],ratio=va['ratio'],repeat=rep,
        mutants=va['mutants'],vanilla_seconds=va['seconds'],memo_seconds=me['seconds'],
        gain_pct=100*(1-me['seconds']/va['seconds']),
        vanilla_dm=va['dm_score'],memo_dm=me['dm_score'],dm_error_abs=abs(va['dm_score']-me['dm_score']),
        vanilla_classic=va['classic_score'],memo_classic=me['classic_score'],
        classic_error_abs=abs(va['classic_score']-me['classic_score']),
        classification_mismatches=mismatch,compared_predictions=count,
        probability_outputs_hash_equal=ha==hb)
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(row,indent=2),encoding='utf8')
    temporary.replace(path)
    return row

def collect_rows(root):
    rows=[json.loads(p.read_text()) for p in sorted((root/'results').rglob('comparison_*.json'))]
    if rows:
        output=root/'local_results.csv'
        temp=output.with_suffix('.csv.tmp')
        with temp.open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        temp.replace(output)
    return rows
