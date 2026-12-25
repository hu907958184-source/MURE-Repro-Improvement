"""Analyze the paired three-method experiment. No training or rerunning required.
Reads exact label files (or SHA-256-deduplicated copies in predictions/).
Use --partial only to check complete triples while a benchmark is running.
"""
import hashlib, json, re, sys, statistics as st, csv, collections, itertools
from pathlib import Path
from datetime import datetime
import numpy as np
ROOT=Path(__file__).resolve().parent
partial='--partial' in sys.argv
assert __debug__, 'Run the validation scripts without -O.'
out=ROOT/('partial' if partial else 'analysis')
out.mkdir(exist_ok=True)
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save_table(name, rows):
    if not rows: return
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save_obj(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def gain(a,b):
    return 100*(1-a/b)
def key(d):
    return tuple(d[x] for x in ('model','pct','seed','repeat'))
def sd(x):
    return st.stdev(x) if len(x)>1 else None
def scan():
    status=load(ROOT/'run_status.json')
    schedule=load(ROOT/'schedule.json')
    manifest=load(ROOT/'setup_manifest.json')
    names=('vanilla','mure','adaptive')
    pts=load(ROOT/'point_index.json') if (ROOT/'point_index.json').exists() else {}
    if not partial:
        assert len(status['done'])==len(schedule)==108 and status['state']=='finished'
        assert len(pts)==12, 'Run index_inputs.py when auditing a new experiment'
    for rel,h in {**status['hashes'],**manifest['sources']}.items():
        assert sha(ROOT/rel)==h,rel
    ref={(e['model'],round(100*e['ratio']),e['seed']):e for e in manifest['inputs']}
    assert len(ref)==12
    triples=collections.defaultdict(dict)
    for task in schedule:
        if task['key'] in status['done']:
            triples[key(task)][task['method']]=task
    runs,groups,checks,pairs=[],[],[],[]
    choices={}
    rec={}
    for block,tt in sorted(triples.items()):
        if len(tt)<3 and partial: continue
        assert set(tt)==set(names)
        m,q,s,r=block
        meta=dict(model=m,pct=q,seed=s,repeat=r)
        archive=ref[m,q,s]
        loc='%s_%d_%02d'%(m,s,q)
        expected_ids=set(pts[loc]['points']) if pts else None
        if pts:
            assert pts[loc]['archive_sha256']==archive['archive']['sha256']
        path=ROOT/'results'/m/f'seed_{s}'/f'ratio_{q:02}'/f'repeat_{r}'
        data,probs,labels={},{},{}
        for name in names:
            task=tt[name]
            row=status['done'][task['key']]
            files={}
            for fname,fsha in row['files'].items():
                f=path/fname
                if not f.is_file() and fname.endswith('.npz'):
                    f=ROOT/'predictions'/(fsha+'.npz')
                assert f.is_file() and sha(f)==fsha,f
                files[fname]=f
            y=data[name]=load(files[name+'.json'])
            assert (y['model'],round(y['ratio']*100),y['seed'],y['repeat'],y['method'])==(*block,name)
            assert y['seconds']==row['test']>0 and y['tested']==y['mutants']==archive['mutants']
            assert y['model_sha256']==archive['model_file']['sha256']
            assert y['dataset_sha256']==manifest['dataset']['sha256'] and y['test_images']==10000
            assert y['archive_sha256']==archive['archive']['sha256']
            assert y['source_sha256']==manifest[('adaptive' if name=='adaptive' else 'original')+'_memo_source']['sha256']
            assert y['killed_mutants']==len(set(y['killed_mutant_ids']))
            assert abs(y['classic_score']-y['killed_mutants']/y['mutants'])<1e-12
            assert abs(y['deepmutation_score']-y['killed_class_sum']/(y['mutants']*10))<1e-12
            probs[name]=load(files[name+'_audit.json'])
            with np.load(files[name+'_labels.npz'],allow_pickle=False) as npz:
                ids=sorted(npz.files)
                assert set(ids)==set(probs[name]) and len(ids)==y['mutants']
                assert set(y['killed_mutant_ids']).issubset(set(ids))
                if expected_ids is None: expected_ids=set(ids)
                assert expected_ids==set(ids)
                labels[name]=np.stack([npz[uid] for uid in ids])
                assert labels[name].shape==(y['mutants'],10000) and labels[name].dtype==np.uint8 and labels[name].max()<10
                assert all(v['shape']==[10000,10] and v['dtype']=='float32' and len(v['sha256'])==64 for v in probs[name].values())
            setup=used=full=None
            if name=='adaptive':
                log=(ROOT/'logs'/(task['key']+'.log')).read_text(encoding='utf-8',errors='replace')
                times={int(z[0]):(int(z[1]),float(z[2])) for z in re.findall(r'boundary=\((-?\d+),\), mutants=(\d+),cache_setup_seconds=([0-9.]+)',log)}
                elapsed={int(z[0]):float(z[1]) for z in re.findall(r'boundary=\((-?\d+),\),cache_run_seconds=([0-9.]+)',log)}
                decisions=sorted(y['group_decisions'],key=lambda d:d['boundary'])
                assert len(times)==len(elapsed)==len(decisions)
                used=full=0
                setup=0.0
                for g in decisions:
                    b,=g['boundary']
                    n,sec=times[b]
                    assert n==g['mutants'] and (sec>0)==g['use_cache']
                    if g['use_cache']: used+=n
                    else: full+=n
                    setup+=sec
                    if pts: assert pts[loc]['earliest_layer_counts'][str(b+1)]==n
                    groups.append(dict(**meta,boundary_index=b,earliest_mutated_layer_index=b+1,mutants=n,route='cache' if g['use_cache'] else 'full',setup_s=sec,group_execution_s=elapsed[b]))
                assert used+full==y['mutants']
                ident=(m,q,s)
                if ident in choices: assert choices[ident]==decisions
                choices[ident]=decisions
                rec[ident]=dict(model=m,pct=q,seed=s,mutants=y['mutants'],targets_per_mutant=(pts[loc]['targets_per_mutant'] if pts else None),full=full,cache=used,cache_pct=100*used/y['mutants'],classic_score=y['classic_score'],dm_score=y['deepmutation_score'],killed=y['killed_mutants'],killed_class_sum=y['killed_class_sum'],**({k:pts[loc]['operators'][k] for k in ('gf','ws','nai','neb')} if pts else {}))
            runs.append(dict(**meta,method=name,order=task['position'],elapsed_s=y['seconds'],chopping_s=y['chopping_seconds'],cache_setup_s=setup,full=full,cache=used,mutants=y['mutants'],images=y['test_images'],classic_score=y['classic_score'],dm_score=y['deepmutation_score'],killed=y['killed_mutants'],killed_class_sum=y['killed_class_sum'],started_utc=row['start'],completed_utc=row['end'],wall_s=row['wall'],model_sha256=y['model_sha256'],archive_sha256=y['archive_sha256'],dataset_sha256=y['dataset_sha256'],labels_npz_sha256=row['files'][name+'_labels.npz']))
        van=data['vanilla']
        for name in names[1:]:
            z=data[name]
            diff=labels[name]!=labels['vanilla']
            checks.append(dict(**meta,method=name,reference='vanilla',mutants=len(expected_ids),class_checks=diff.size,class_mismatches=int(diff.sum()),mutants_with_mismatch=int(np.any(diff,axis=1).sum()),probability_hash_mismatches=sum(probs[name][k]!=probs['vanilla'][k] for k in expected_ids),killed_id_symmetric_diff=len(set(z['killed_mutant_ids'])^set(van['killed_mutant_ids'])),classic_abs_diff=abs(z['classic_score']-van['classic_score']),dm_abs_diff=abs(z['deepmutation_score']-van['deepmutation_score']),same_inputs=True))
        v,o,a=(data[t]['seconds'] for t in names)
        pairs.append(dict(**meta,order=' > '.join(sorted(names,key=lambda n:tt[n]['position'])),vanilla_s=v,mure_s=o,adaptive_s=a,mure_vs_vanilla_pct=gain(o,v),adaptive_vs_vanilla_pct=gain(a,v),adaptive_vs_mure_pct=gain(a,o),mure_minus_adaptive_s=o-a,adaptive_faster=int(a<o)))
    if not pairs:
        print('No complete triples yet');return
    def aggregate(rows,model,pct,seed=None):
        by=dict(model=model,pct=pct)
        if seed is not None: by['seed']=seed
        use=[d for d in rec.values() if all(d[k]==v for k,v in by.items())]
        f=sum(d['full'] for d in use);c=sum(d['cache'] for d in use)
        by.update(n_pairs=len(rows),n_seeds=len(use),mutants=f+c,full=f,cache=c,cache_pct=100*c/(f+c))
        for name in names:
            times=[d[name+'_s'] for d in rows]
            by.update({name+'_mean_s':st.mean(times),name+'_sd_s':sd(times)})
        for measure in ['mure_vs_vanilla','adaptive_vs_vanilla','adaptive_vs_mure']:
            nums=[d[measure+'_pct'] for d in rows]
            by.update({measure+'_pct':st.mean(nums),measure+'_sd_pp':sd(nums),measure+'_median_pct':st.median(nums),measure+'_wins':sum(x>0 for x in nums)})
        by.update(mean_mure_minus_adaptive_s=st.mean(d['mure_minus_adaptive_s'] for d in rows))
        return by
    summary=[aggregate(list(batch),*k) for k,batch in itertools.groupby(pairs,lambda d:key(d)[:2])]
    per_seed=[aggregate(list(batch),*k) for k,batch in itertools.groupby(pairs,lambda d:key(d)[:3])]
    for nm,values in [('summary',summary),('by_seed',per_seed),('paired_times',pairs),('runs',runs),('prediction_checks',checks),('routes',list(rec.values())),('group_decisions',groups)]:
        save_table(nm,values)
    totals={k:sum(z[k] for z in checks) for k in ('class_checks','class_mismatches','probability_hash_mismatches','killed_id_symmetric_diff')}
    valid=dict(state=status['state'],runs=len(runs),triples=len(pairs),pairs_vs_vanilla=len(checks),archives=len(rec),mutants=sum(v['mutants'] for v in rec.values()),**totals,
        max_abs_classic_diff=max(z['classic_abs_diff'] for z in checks),max_abs_dm_diff=max(z['dm_abs_diff'] for z in checks),checked_probability_arrays=sum(z['mutants'] for z in checks),
        matched_all_inputs=all(z['same_inputs'] for z in checks),archive_indices_checked=bool(pts),stable_routes_across_available_repeats=True,seconds_measured=sum(z['elapsed_s'] for z in runs),
        start=status['start'],end=status.get('end'),wall_s=(datetime.fromisoformat(status['end'])-datetime.fromisoformat(status['start'])).total_seconds() if status.get('end') else None,
        process_errors=status['errors'],flagged_blocks=status.get('audit_flags',[]))
    if not partial:
        assert valid['class_checks']==142560000 and valid['checked_probability_arrays']==14256
        assert len(runs)==108 and len(pairs)==36 and len(checks)==72 and len(rec)==12
        assert len(summary)==6 and len(per_seed)==12 and all(k['n_pairs']==6 for k in summary)
        assert all([sorted(z['order'] for z in runs if z['model']==m and z['pct']==q and z['seed']==s and z['method']==nm)==[1,2,3] for m,q,s in rec for nm in names])
    save_obj('validation',valid)
    save_obj('overview',dict(summary=summary,by_seed=per_seed,routes=list(rec.values()),pairs=pairs,validation=valid))
    print(json.dumps(valid))
    for d in summary:
        print(d['model'],d['pct'],d['n_pairs'],*[round(d[k],3) for k in ('vanilla_mean_s','mure_mean_s','adaptive_mean_s','adaptive_vs_vanilla_pct','adaptive_vs_mure_pct')],d['adaptive_vs_mure_wins'],d['cache'],d['full'])
if __name__=='__main__':scan()
