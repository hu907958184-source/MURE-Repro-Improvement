"""Run the 36 timed tasks sequentially with balanced method ordering."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHOD_ORDERS = [('vanilla', 'mure', 'adaptive'),
                 ('mure', 'adaptive', 'vanilla'),
                 ('adaptive', 'vanilla', 'mure')]
CONFIGS = [('fcnn-mnist', 42), ('lenet5-mnist', 42),
           ('fcnn-mnist', 43), ('lenet5-mnist', 43)]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-new', type=int, default=0)
    args = parser.parse_args()
    schedule = []
    for repeat in (1, 2, 3):
        for index, (model, seed) in enumerate(CONFIGS):
            for method in METHOD_ORDERS[(repeat - 1 + index) % 3]:
                schedule.append({'model': model, 'seed': seed, 'repeat': repeat, 'method': method})
    if len(schedule) != 36:
        raise RuntimeError('Schedule is not the requested size.')

    state_file = ROOT / 'run_status.json'
    state = json.loads(state_file.read_text(encoding='utf-8')) if state_file.exists() else {
        'created_utc': stamp(), 'total': len(schedule), 'completed': {}, 'failed': []}
    if state.get('total') != len(schedule):
        raise RuntimeError('Existing status belongs to a different schedule.')
    (ROOT / 'logs').mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1',
               TF_NUM_INTRAOP_THREADS='4', TF_NUM_INTEROP_THREADS='2',
               OMP_NUM_THREADS='4', TF_ENABLE_ONEDNN_OPTS='0')
    count = 0
    for task in schedule:
        model, seed, repeat, method = (task[k] for k in ('model', 'seed', 'repeat', 'method'))
        key = '%s_seed%d_repeat%d_%s' % (model, seed, repeat, method)
        out = ROOT / 'results' / model / ('seed_%d' % seed) / ('repeat_%d' % repeat)
        result_file = out / (method + '.json')
        if key in state['completed'] and result_file.exists() and (out / (method + '_labels.npz')).exists():
            continue
        if args.max_new and count >= args.max_new:
            break
        log = ROOT / 'logs' / (key + '.log')
        task_start = stamp()
        print('START %d/%d %s' % (len(state['completed']) + 1, len(schedule), key), flush=True)
        start = time.perf_counter()
        with log.open('w', encoding='utf-8', errors='replace') as fp:
            result = subprocess.run([sys.executable, str(ROOT / 'run_one.py'),
                                     '--model', model, '--seed', str(seed),
                                     '--method', method, '--repeat', str(repeat)],
                                    stdout=fp, stderr=subprocess.STDOUT, env=env)
        wall = time.perf_counter() - start
        if result.returncode != 0 or not result_file.exists():
            detail = {'task': task, 'exit_code': result.returncode, 'log': str(log),
                      'finished_utc': stamp(), 'wall_seconds': wall}
            state['failed'].append(detail)
            state['status'] = 'failed'
            save(state_file, state)
            print('FAILED ' + json.dumps(detail), flush=True)
            print('\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-25:]), flush=True)
            sys.exit(1)
        measured = json.loads(result_file.read_text(encoding='utf-8'))
        state['completed'][key] = {'task': task, 'started_utc': task_start, 'finished_utc': stamp(),
                                   'wall_seconds': wall, 'test_seconds': measured['seconds'],
                                   'deepmutation_score': measured['deepmutation_score'],
                                   'classic_score': measured['classic_score']}
        state['status'] = 'running' if len(state['completed']) < len(schedule) else 'completed'
        save(state_file, state)
        count += 1
        print('DONE %d/%d %s test=%.2fs wall=%.2fs' %
              (len(state['completed']), len(schedule), key, measured['seconds'], wall), flush=True)
    if len(state['completed']) == len(schedule):
        state['status'] = 'completed'
        state['finished_utc'] = stamp()
        save(state_file, state)
    print('STATUS %s %d/%d' % (state.get('status'), len(state['completed']), len(schedule)), flush=True)


if __name__ == '__main__':
    run()
