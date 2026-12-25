"""Check all predictions and prepare traceable three-way timing summaries."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
METHODS = ('vanilla', 'mure', 'adaptive')
MODELS = ('fcnn-mnist', 'lenet5-mnist')


def write_csv(name, rows, fields):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    status = json.loads((ROOT / 'run_status.json').read_text(encoding='utf-8'))
    if status.get('status') != 'completed' or len(status['completed']) != 36:
        raise RuntimeError('The 36-run experiment is not complete.')
    records = {}
    for model in MODELS:
        for seed in (42, 43):
            for repeat in (1, 2, 3):
                for method in METHODS:
                    directory = ROOT / 'results' / model / ('seed_%d' % seed) / ('repeat_%d' % repeat)
                    data = json.loads((directory / (method + '.json')).read_text(encoding='utf-8'))
                    if (data['model'], data['seed'], data['repeat'], data['method']) != (model, seed, repeat, method):
                        raise RuntimeError('Result metadata does not match its path.')
                    key = '%s_seed%d_repeat%d_%s' % (model, seed, repeat, method)
                    data['wall_seconds'] = status['completed'][key]['wall_seconds']
                    records[(model, seed, repeat, method)] = data

    runs, pairs, decisions = [], [], []
    for (model, seed, repeat, method), d in records.items():
        runs.append({k: d[k] for k in ('model', 'seed', 'repeat', 'method', 'seconds', 'wall_seconds',
                                         'mutants', 'test_images', 'classic_score', 'deepmutation_score',
                                         'killed_mutants', 'killed_class_sum', 'model_sha256',
                                         'archive_sha256', 'dataset_sha256', 'source_sha256')})
        for x in d.get('group_decisions', []):
            decisions.append({'model': model, 'seed': seed, 'repeat': repeat,
                              'boundary': str(tuple(x['boundary'])), 'mutants': x['mutants'],
                              'route': 'cache' if x['use_cache'] else 'full_execution'})

    for model in MODELS:
        for seed in (42, 43):
            for repeat in (1, 2, 3):
                base = records[(model, seed, repeat, 'vanilla')]
                directory = ROOT / 'results' / model / ('seed_%d' % seed) / ('repeat_%d' % repeat)
                with np.load(directory / 'vanilla_labels.npz', allow_pickle=False) as original:
                    for method in ('mure', 'adaptive'):
                        other = records[(model, seed, repeat, method)]
                        same_inputs = all(base[x] == other[x] for x in ('model_sha256', 'archive_sha256', 'dataset_sha256'))
                        if not same_inputs:
                            raise RuntimeError('Input hashes differ between paired runs.')
                        differences, total = 0, 0
                        with np.load(directory / (method + '_labels.npz'), allow_pickle=False) as actual:
                            if set(original.files) != set(actual.files):
                                raise RuntimeError('Mutant IDs differ between paired runs.')
                            for uid in original.files:
                                a, b = original[uid], actual[uid]
                                if a.shape != b.shape:
                                    raise RuntimeError('Prediction shapes differ.')
                                total += a.size
                                differences += int(np.count_nonzero(a != b))
                        killed_equal = set(base['killed_mutant_ids']) == set(other['killed_mutant_ids'])
                        scores_equal = (abs(base['classic_score'] - other['classic_score']) < 1e-12 and
                                        abs(base['deepmutation_score'] - other['deepmutation_score']) < 1e-12)
                        pairs.append({'model': model, 'seed': seed, 'repeat': repeat, 'method': method,
                                      'compared_predictions': total, 'class_differences': differences,
                                      'killed_ids_equal': killed_equal, 'scores_equal': scores_equal,
                                      'input_hashes_equal': same_inputs,
                                      'vanilla_seconds': base['seconds'], 'method_seconds': other['seconds'],
                                      'gain_vs_vanilla_pct': 100 * (base['seconds'] - other['seconds']) / base['seconds']})

    summaries, per_seed = [], []
    for model in MODELS:
        for method in METHODS:
            ds = [records[(model, seed, rep, method)] for seed in (42, 43) for rep in (1, 2, 3)]
            values = [d['seconds'] for d in ds]
            gains = [p['gain_vs_vanilla_pct'] for p in pairs if p['model'] == model and p['method'] == method]
            summaries.append({'model': model, 'method': method, 'runs': len(values),
                              'seconds_mean': statistics.mean(values), 'seconds_sd': statistics.stdev(values),
                              'seconds_min': min(values), 'seconds_max': max(values),
                              'gain_vs_vanilla_paired_mean_pct': statistics.mean(gains) if gains else 0.0})
            for seed in (42, 43):
                v = [records[(model, seed, rep, method)]['seconds'] for rep in (1, 2, 3)]
                per_seed.append({'model': model, 'seed': seed, 'method': method, 'runs': len(v),
                                 'seconds_mean': statistics.mean(v), 'seconds_min': min(v), 'seconds_max': max(v)})

    adaptive_vs_mure = []
    for model in MODELS:
        for seed in (42, 43):
            for rep in (1, 2, 3):
                original = records[(model, seed, rep, 'mure')]['seconds']
                adaptive = records[(model, seed, rep, 'adaptive')]['seconds']
                adaptive_vs_mure.append({'model': model, 'seed': seed, 'repeat': rep,
                                         'mure_seconds': original, 'adaptive_seconds': adaptive,
                                         'adaptive_gain_vs_mure_pct': 100 * (original - adaptive) / original})
    write_csv('per_run.csv', runs, list(runs[0]))
    write_csv('per_seed.csv', per_seed, list(per_seed[0]))
    write_csv('summary.csv', summaries, list(summaries[0]))
    write_csv('prediction_pairs.csv', pairs, list(pairs[0]))
    write_csv('adaptive_vs_mure.csv', adaptive_vs_mure, list(adaptive_vs_mure[0]))
    if decisions:
        write_csv('adaptive_group_choices.csv', decisions, list(decisions[0]))
    summary = {'runs': len(runs), 'paired_comparisons': len(pairs),
               'total_predicted_class_comparisons': sum(p['compared_predictions'] for p in pairs),
               'class_differences': sum(p['class_differences'] for p in pairs),
               'all_killed_ids_equal': all(p['killed_ids_equal'] for p in pairs),
               'all_scores_equal': all(p['scores_equal'] for p in pairs),
               'all_input_hashes_equal': all(p['input_hashes_equal'] for p in pairs),
               'timing': summaries,
               'adaptive_vs_mure_mean_pct': {m: statistics.mean(x['adaptive_gain_vs_mure_pct']
                                                for x in adaptive_vs_mure if x['model'] == m) for m in MODELS},
               'definitions': {'gain_vs_vanilla_paired_mean_pct': 'Mean of (vanilla - method) / vanilla * 100 per matched seed and repeat.',
                               'adaptive_gain_vs_mure_pct': '(original Mure - adaptive Mure) / original Mure * 100 per matched seed and repeat.',
                               'seconds': 'Tester initialization, grouping, execution and prediction capture; model/data loading and result saving excluded.',
                               'replication_unit': 'Two trained seeds, one mutant archive per seed, three time repetitions; repetitions are not independent trainings.'}}
    (OUT / 'comparison.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
