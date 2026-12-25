from pathlib import Path
import csv
import json
import statistics

import numpy as np

root = Path(__file__).resolve().parent
results = root / 'results'
analysis = root / 'analysis'
analysis.mkdir(exist_ok=True)
times = []
pairs = []
all_hashes = set()
for boundary, expected, choice in [(0, 72, 'full'), (2, 44, 'cache')]:
    for repeat in (1, 2, 3):
        folder = results / f'boundary_{boundary}' / f'repeat_{repeat}'
        records = {route: json.loads((folder / f'{route}.json').read_text(encoding='utf-8')) for route in ('full', 'cache')}
        for route, item in records.items():
            assert item['boundary'] == [boundary] and item['mutants'] == expected
            assert item['repeat'] == repeat and item['forced_route'] == route
            assert item['automatic_route'] == choice and item['test_images'] == 10000
            all_hashes.add(tuple(item[k] for k in ('model_sha256', 'archive_sha256', 'dataset_sha256', 'adaptive_source_sha256')))
            times.append({k: item[k] for k in ('model','seed','ratio','test_images','mutants','repeat','forced_route','automatic_route','cache_setup_seconds','group_execution_seconds','group_total_seconds','do_mutation_testing_wall_seconds')} | {'boundary':boundary})
        assert records['full']['classic_score'] == records['cache']['classic_score']
        assert records['full']['deepmutation_score'] == records['cache']['deepmutation_score']
        assert set(records['full']['killed_mutant_ids']) == set(records['cache']['killed_mutant_ids'])
        with np.load(folder / 'full_labels.npz') as full, np.load(folder / 'cache_labels.npz') as cache:
            assert set(full.files) == set(cache.files) and len(full.files) == expected
            comparisons = sum(full[k].size for k in full.files)
            mismatches = sum(int(np.count_nonzero(full[k] != cache[k])) for k in full.files)
        t_full = records['full']['group_total_seconds']
        t_cache = records['cache']['group_total_seconds']
        pairs.append({'boundary':boundary,'mutants':expected,'repeat':repeat,'automatic_route':choice,'full_seconds':t_full,'cache_seconds':t_cache,'full_minus_cache_seconds':t_full-t_cache,'class_prediction_comparisons':comparisons,'class_mismatches':mismatches,'scores_and_killed_ids_match':True})
assert len(all_hashes) == 1
for name, rows in [('group_times.csv', times),('group_pairs.csv', pairs)]:
    with (analysis/name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
groups=[]
for boundary in (0,2):
    rows=[r for r in pairs if r['boundary']==boundary]
    groups.append({'boundary':boundary,'mutants':rows[0]['mutants'],'automatic_route':rows[0]['automatic_route'],'full_mean_s':statistics.mean(r['full_seconds'] for r in rows),'cache_mean_s':statistics.mean(r['cache_seconds'] for r in rows),'full_values_s':[r['full_seconds'] for r in rows],'cache_values_s':[r['cache_seconds'] for r in rows],'mean_full_minus_cache_s':statistics.mean(r['full_minus_cache_seconds'] for r in rows),'prediction_comparisons':sum(r['class_prediction_comparisons'] for r in rows),'class_mismatches':sum(r['class_mismatches'] for r in rows)})
summary={'design':'FCNN + MNIST, seed 42, 1% mutant archive. Two selected groups; full and cached routes measured in fresh processes, three repetitions each.','run_count':len(times),'groups':groups,'prediction_comparisons':sum(r['class_prediction_comparisons'] for r in pairs),'class_mismatches':sum(r['class_mismatches'] for r in pairs),'same_scores_and_killed_ids':all(r['scores_and_killed_ids_match'] for r in pairs),'timing_scope':'Cache preparation, group execution, prediction capture; excludes model/data loading, tester initialization, file opening and result saving.','note':'Separate diagnostic; timings are not additive components of the 36 main runs. Repeated comparisons are not unique test cases.'}
(analysis/'group_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
