"""One measured mutation-testing run, including independent output checks."""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1',
                  TF_NUM_INTRAOP_THREADS='4', TF_NUM_INTEROP_THREADS='2',
                  OMP_NUM_THREADS='4', TF_ENABLE_ONEDNN_OPTS='0',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['fcnn-mnist', 'lenet5-mnist'], required=True)
    parser.add_argument('--seed', type=int, choices=[42, 43], required=True)
    parser.add_argument('--method', choices=['vanilla', 'mure', 'adaptive'], required=True)
    parser.add_argument('--repeat', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--pct', type=int, choices=[1,3,5], required=True)
    args = parser.parse_args()
    source = ROOT / 'sources' / ('adaptive' if args.method == 'adaptive' else 'original')
    sys.path.insert(0, str(source))
    import numpy as np
    import tensorflow as tf
    import keras
    from mt.vanilla.vanilla_mutation_testing import VanillaMutationTesting
    from mt.memo.memoized_mutation_testing import MemoizedMutationTester

    manifest = json.loads((ROOT / 'setup_manifest.json').read_text(encoding='utf-8'))
    for rel,h in manifest['sources'].items():
        if sha(ROOT/rel)!=h: raise RuntimeError('Changed source: '+rel)
    expected = next(x for x in manifest['inputs'] if x['model'] == args.model and x['seed'] == args.seed and x['ratio']==args.pct/100)
    base = ROOT / 'inputs' / args.model / ('seed_%d' % args.seed)
    model_path = base / 'model.keras'
    archive = base / 'generation_00' / ('ratio_%02d'%args.pct) / 'mutants.tar.gz'
    data_path = ROOT / 'data' / 'mnist.npz'
    checks = {'model_sha256': sha(model_path), 'archive_sha256': sha(archive),
              'dataset_sha256': sha(data_path)}
    if (checks['model_sha256'] != expected['model_file']['sha256'] or
            checks['archive_sha256'] != expected['archive']['sha256'] or
            checks['dataset_sha256'] != manifest['dataset']['sha256']):
        raise RuntimeError('Input hash verification failed.')

    keras.utils.set_random_seed(args.seed * 10000 + args.pct)
    with np.load(data_path, allow_pickle=False) as data:
        x = np.expand_dims(data['x_test'], -1) / 255.
        y = data['y_test'].reshape(-1)
    if x.shape != (10000, 28, 28, 1) or y.shape != (10000,):
        raise RuntimeError('Unexpected MNIST test-set shape.')
    model = keras.models.load_model(str(model_path))
    tester_class = VanillaMutationTesting if args.method == 'vanilla' else MemoizedMutationTester

    # The same prediction-capture hook is applied to every method. It keeps the
    # unmodified prediction output for audit and adds a comparable runtime cost.
    predicted = {}
    active = [None]
    old_predict = keras.Model.predict
    old_test = tester_class._test_mutant

    def audited_predict(self, *a, **kw):
        value = old_predict(self, *a, **kw)
        if active[0] is not None:
            predicted[str(active[0])] = value
        return value

    def audited_test(self, uid, mutant):
        active[0] = uid
        try:
            return old_test(self, uid, mutant)
        finally:
            active[0] = None

    keras.Model.predict = audited_predict
    tester_class._test_mutant = audited_test
    decisions = []
    if args.method == 'adaptive':
        old_decision = tester_class._should_use_cache

        def audited_decision(self, deps, mutant_count):
            choice = bool(old_decision(self, deps, mutant_count))
            decisions.append({'boundary': list(deps), 'mutants': int(mutant_count), 'use_cache': choice})
            return choice

        tester_class._should_use_cache = audited_decision

    print('START', args.model, args.seed, args.method, args.repeat, flush=True)
    t0 = time.perf_counter()
    tester = tester_class(model, x, y, str(archive))
    tester.do_mutation_testing()
    elapsed = time.perf_counter() - t0
    chop = float(tester.get_chopping_time()) if args.method!='vanilla' else None
    total = tester.get_num_total_mutants()
    tested = tester.get_num_tested_mutants()
    if total != expected['mutants'] or tested != total or len(predicted) != total:
        raise RuntimeError('Unexpected count: expected %d; total %d; tested %d; captured %d' %
                           (expected['mutants'], total, tested, len(predicted)))

    # Independently re-calculate both scores from the captured class predictions.
    right_original = tester._original_predictions == y
    label_arrays, audit, killed = {}, {}, []
    killed_class_sum = 0
    for uid, values in predicted.items():
        values = np.asarray(values)
        if values.shape != (10000, 10):
            raise RuntimeError('Unexpected prediction shape for ' + uid)
        labels = values.argmax(axis=1).astype(np.uint8)
        mask = right_original & (labels != y)
        if np.any(mask):
            killed.append(uid)
        killed_class_sum += len(np.unique(y[mask]))
        label_arrays[uid] = labels
        audit[uid] = {'shape': list(values.shape), 'dtype': str(values.dtype),
                      'sha256': hashlib.sha256(values.tobytes(order='C')).hexdigest()}
    classic = float(tester.get_classic_mutation_score())
    deepmutation = float(tester.get_dm_mutation_score())
    if abs(classic - len(killed) / total) > 1e-12:
        raise RuntimeError('Classic score did not match independent reconstruction.')
    if abs(deepmutation - killed_class_sum / (total * 10)) > 1e-12:
        raise RuntimeError('DeepMutation score did not match independent reconstruction.')

    output = ROOT / 'results' / args.model / ('seed_%d' % args.seed) / ('ratio_%02d'%args.pct) / ('repeat_%d' % args.repeat)
    output.mkdir(parents=True, exist_ok=True)
    npz_final = output / (args.method + '_labels.npz')
    npz_temp = output / (args.method + '_labels.tmp.npz')
    np.savez_compressed(npz_temp, **label_arrays)
    os.replace(npz_temp, npz_final)
    atomic_json(output / (args.method + '_audit.json'), audit)
    data = {'model': args.model, 'seed': args.seed, 'ratio': args.pct/100, 'generation': 0,
            'method': args.method, 'repeat': args.repeat, 'seconds': elapsed, 'chopping_seconds':chop,
            'mutants': total, 'tested': tested, 'test_images': len(y),
            'classic_score': classic, 'deepmutation_score': deepmutation,
            'killed_mutants': len(killed), 'killed_mutant_ids': sorted(killed),
            'killed_class_sum': killed_class_sum, 'group_decisions': decisions,
            'timing_scope': 'Tester initialization, grouping, execution and prediction capture; model/data loading and result saving excluded.',
            'source_sha256': sha(source / 'mt' / 'memo' / 'memoized_mutation_testing.py'),
            'python': sys.version.split()[0], 'tensorflow': tf.__version__,
            'keras': keras.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
            'finished_utc': datetime.now(timezone.utc).isoformat(), **checks}
    atomic_json(output / (args.method + '.json'), data)
    print('COMPLETE', json.dumps({k: data[k] for k in ('model', 'seed', 'method', 'repeat', 'seconds', 'deepmutation_score', 'classic_score')}), flush=True)


if __name__ == '__main__':
    main()
