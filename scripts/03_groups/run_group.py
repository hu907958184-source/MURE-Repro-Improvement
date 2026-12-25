"""Time one selected mutant group with its execution route explicitly forced."""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1',
                  TF_NUM_INTRAOP_THREADS='4', TF_NUM_INTEROP_THREADS='2',
                  OMP_NUM_THREADS='4', TF_ENABLE_ONEDNN_OPTS='0',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent / 'rq1_three_methods'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--boundary', type=int, choices=[0, 2], required=True)
    p.add_argument('--route', choices=['cache', 'full'], required=True)
    p.add_argument('--repeat', type=int, choices=[1, 2, 3], required=True)
    a = p.parse_args()
    source = EXPERIMENT / 'sources' / 'adaptive'
    sys.path.insert(0, str(source))
    import numpy as np
    import tensorflow as tf
    import keras
    from mt.memo.memoized_mutation_testing import MemoizedMutationTester

    manifest = json.loads((EXPERIMENT / 'setup_manifest.json').read_text(encoding='utf-8'))
    expected = next(x for x in manifest['inputs'] if x['model'] == 'fcnn-mnist' and x['seed'] == 42)
    input_dir = EXPERIMENT / 'inputs' / 'fcnn-mnist' / 'seed_42'
    model_path = input_dir / 'model.keras'
    archive = input_dir / 'generation_00' / 'ratio_01' / 'mutants.tar.gz'
    data_path = EXPERIMENT / 'data' / 'mnist.npz'
    hashes = {'model_sha256': digest(model_path), 'archive_sha256': digest(archive),
              'dataset_sha256': digest(data_path),
              'adaptive_source_sha256': digest(source / 'mt' / 'memo' / 'memoized_mutation_testing.py')}
    if (hashes['model_sha256'] != expected['model_file']['sha256'] or
        hashes['archive_sha256'] != expected['archive']['sha256'] or
        hashes['dataset_sha256'] != manifest['dataset']['sha256'] or
        hashes['adaptive_source_sha256'] != manifest['adaptive_memo_source']['sha256']):
        raise RuntimeError('Input or adaptive source hash does not match the main experiment.')
    keras.utils.set_random_seed(420001)
    with np.load(data_path, allow_pickle=False) as data:
        x = np.expand_dims(data['x_test'], -1) / 255.
        y = data['y_test'].reshape(-1)
    if x.shape != (10000, 28, 28, 1) or y.shape != (10000,):
        raise RuntimeError('Unexpected MNIST test set.')
    model = keras.models.load_model(str(model_path))
    tester = MemoizedMutationTester(model, x, y, str(archive))
    boundary = (a.boundary,)
    members = tester._mutant_clusters[boundary]
    expected_count = 72 if a.boundary == 0 else 44
    if len(members) != expected_count:
        raise RuntimeError('Mutant group membership changed.')
    automatic = bool(tester._should_use_cache(boundary, len(members)))
    tester._mutant_clusters = {boundary: members}
    tester._num_total_mutants = len(members)
    tester._num_tested_mutants = len(members)

    # Select the route in this diagnostic only; the source file stays unchanged.
    tester._should_use_cache = types.MethodType(lambda self, deps, count: a.route == 'cache', tester)
    predictions, active = {}, [None]
    old_predict, old_test = keras.Model.predict, tester._test_mutant

    def capture_predict(self, *args, **kwargs):
        value = old_predict(self, *args, **kwargs)
        if active[0] is not None:
            predictions[str(active[0])] = value
        return value

    def capture_test(uid, mutant):
        active[0] = uid
        try:
            return old_test(uid, mutant)
        finally:
            active[0] = None

    keras.Model.predict = capture_predict
    tester._test_mutant = capture_test
    captured = io.StringIO()
    print('START boundary=%s route=%s repeat=%d' % (boundary, a.route, a.repeat), flush=True)
    with contextlib.redirect_stdout(captured):
        t0 = time.perf_counter()
        tester.do_mutation_testing()
        overall = time.perf_counter() - t0
    log = captured.getvalue()
    print(log, flush=True)
    match = re.search(r'cache_setup_seconds=([0-9.]+)', log)
    run_match = re.search(r'cache_run_seconds=([0-9.]+),cache_total_seconds=([0-9.]+)', log)
    if not match or not run_match:
        raise RuntimeError('Could not read the group timing emitted by the adaptive code.')
    setup, execution, total = float(match.group(1)), float(run_match.group(1)), float(run_match.group(2))
    if abs((setup + execution) - total) > 0.000002:
        raise RuntimeError('Group timing parts do not add up.')
    if len(predictions) != expected_count or set(predictions) != set(map(str, members)):
        raise RuntimeError('Captured mutant IDs do not match the selected group.')
    original_correct = tester._original_predictions == y
    labels, killed = {}, []
    killed_class_sum = 0
    for uid, values in predictions.items():
        values = np.asarray(values)
        if values.shape != (10000, 10):
            raise RuntimeError('Unexpected prediction shape for mutant ' + uid)
        arr = values.argmax(axis=1).astype(np.uint8)
        mask = original_correct & (arr != y)
        if np.any(mask):
            killed.append(uid)
        killed_class_sum += len(np.unique(y[mask]))
        labels[uid] = arr
    classic = len(killed) / expected_count
    dm = killed_class_sum / (expected_count * 10)
    if abs(classic - float(tester.get_classic_mutation_score())) > 1e-12 or abs(dm - float(tester.get_dm_mutation_score())) > 1e-12:
        raise RuntimeError('Independent score reconstruction failed.')
    target = ROOT / 'results' / ('boundary_%d' % a.boundary) / ('repeat_%d' % a.repeat)
    target.mkdir(parents=True, exist_ok=True)
    temp = target / (a.route + '_labels.tmp.npz')
    np.savez_compressed(temp, **labels)
    os.replace(temp, target / (a.route + '_labels.npz'))
    result = {'model': 'fcnn-mnist', 'seed': 42, 'ratio': .01, 'test_images': len(y),
              'boundary': list(boundary), 'mutants': expected_count, 'repeat': a.repeat,
              'forced_route': a.route, 'automatic_route': 'cache' if automatic else 'full',
              'cache_setup_seconds': setup, 'group_execution_seconds': execution,
              'group_total_seconds': total, 'do_mutation_testing_wall_seconds': overall,
              'classic_score': classic, 'deepmutation_score': dm,
              'killed_mutant_ids': sorted(killed), 'killed_class_sum': killed_class_sum,
              'tensorflow': tf.__version__, 'keras': keras.__version__, 'numpy': np.__version__,
              'timing_scope': 'Cache preparation (when used) plus group execution and prediction capture; model/data loading, tester initialization, file opening, result saving excluded.',
              'finished_utc': datetime.now(timezone.utc).isoformat(), **hashes}
    save_json(target / (a.route + '.json'), result)
    print('COMPLETE ' + json.dumps({k: result[k] for k in ('boundary', 'mutants', 'forced_route', 'automatic_route', 'repeat', 'group_total_seconds')}), flush=True)


if __name__ == '__main__':
    main()
